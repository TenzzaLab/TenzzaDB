// SPDX-License-Identifier: Apache-2.0
// Scan, Filter, and Projection operators (GPU + tiny-table batched host projection and compress/sort bypass).
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/morsel_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_chunked_filter_proj.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace ops_detail {

// Extracts a mathematically exact lower bound on group multiplicity (`COUNT(*) >= min_out`)
// from a HAVING filter conjunction above a grouped AGGREGATE (with optional pass-through
// PROJECTION). Since `COUNT(x) <= COUNT(*)` universally holds, any `COUNT(*) > K` / `>= K`
// (or `COUNT(x) > K` / `>= K`) predicate safely implies `COUNT(*) >= lb` as a pre-filter while
// ExecuteFilterNode still evaluates all residual predicates on the pruned output groups.
uint64_t ExtractHavingMinGroupCount(const ExecNode &agg_node,
                                    const ExecNode *mid_proj_or_null,
                                    const vector<unique_ptr<Expression>> &filter_exprs) {
    if (agg_node.groups.empty() || agg_node.expressions.empty() || filter_exprs.empty()) {
        return 0ULL;
    }

    const size_t num_keys = agg_node.groups.size();
    std::vector<const Expression *> flat;
    flat.reserve(filter_exprs.size());
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (filter_exprs[i]) {
            FlattenAndExprsForPrune(*filter_exprs[i], flat);
        }
    }

    auto peel_widening_num_cast = [](const Expression *e) -> const Expression * {
        for (int depth = 0; depth < 4 && e != nullptr; ++depth) {
            if (e->GetExpressionClass() != ExpressionClass::BOUND_CAST) {
                break;
            }
            const BoundCastExpression &ce = e->Cast<BoundCastExpression>();
            if (ce.try_cast || !ce.child) {
                break;
            }
            const LogicalTypeId src_id = ce.child->return_type.id();
            const LogicalTypeId dst_id = ce.return_type.id();
            const bool safe_widen =
                (src_id == LogicalTypeId::BIGINT &&
                 (dst_id == LogicalTypeId::HUGEINT || dst_id == LogicalTypeId::DOUBLE ||
                  dst_id == LogicalTypeId::DECIMAL)) ||
                (src_id == LogicalTypeId::INTEGER &&
                 (dst_id == LogicalTypeId::BIGINT || dst_id == LogicalTypeId::HUGEINT ||
                  dst_id == LogicalTypeId::DOUBLE));
            if (!safe_widen) {
                break;
            }
            e = ce.child.get();
        }
        return e;
    };

    auto resolves_to_count_agg = [&](const Expression *e) -> bool {
        e = peel_widening_num_cast(e);
        if (!e) {
            return false;
        }
        if (mid_proj_or_null != nullptr) {
            const Expression *mapped = nullptr;
            if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e->Cast<BoundColumnRefExpression>();
                for (size_t i = 0u; i < mid_proj_or_null->output_bindings.size() &&
                                    i < mid_proj_or_null->expressions.size();
                     ++i) {
                    if (mid_proj_or_null->output_bindings[i] == cr.binding) {
                        mapped = mid_proj_or_null->expressions[i].get();
                        break;
                    }
                }
            } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e->Cast<BoundReferenceExpression>();
                if (br.index < mid_proj_or_null->expressions.size()) {
                    mapped = mid_proj_or_null->expressions[br.index].get();
                }
            }
            e = peel_widening_num_cast(mapped);
            if (!e) {
                return false;
            }
        }
        size_t agg_idx = agg_node.expressions.size();
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e->Cast<BoundColumnRefExpression>();
            for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
                const size_t slot = num_keys + a;
                if (slot < agg_node.output_bindings.size() &&
                    agg_node.output_bindings[slot] == cr.binding) {
                    agg_idx = a;
                    break;
                }
            }
        } else if (e->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e->Cast<BoundReferenceExpression>();
            if (br.index >= num_keys && br.index < num_keys + agg_node.expressions.size()) {
                agg_idx = static_cast<size_t>(br.index - num_keys);
            }
        }
        if (agg_idx >= agg_node.expressions.size() || !agg_node.expressions[agg_idx] ||
            agg_node.expressions[agg_idx]->GetExpressionClass() !=
                ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[agg_idx]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        return (lname == "count_star" || lname == "count");
    };

    uint64_t best_lb = 0ULL;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            continue;
        }
        ExpressionType op = cmp.GetExpressionType();
        const BoundConstantExpression *ce = nullptr;
        if (resolves_to_count_agg(cmp.left.get()) &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            ce = &cmp.right->Cast<BoundConstantExpression>();
        } else if (resolves_to_count_agg(cmp.right.get()) &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            op = FlipGpuComparisonType(op);
            ce = &cmp.left->Cast<BoundConstantExpression>();
        }
        if (!ce || ce->value.IsNull()) {
            continue;
        }
        if (op != ExpressionType::COMPARE_GREATERTHAN &&
            op != ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
            op != ExpressionType::COMPARE_EQUAL) {
            continue;
        }

        const bool strict_gt = (op == ExpressionType::COMPARE_GREATERTHAN);
        uint64_t lb = 0ULL;
        const LogicalTypeId vid = ce->value.type().id();
        if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
            vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) {
            const int64_t kv = ce->value.GetValue<int64_t>();
            if (kv < 0LL) {
                lb = 0ULL;
            } else if (strict_gt) {
                if (kv < std::numeric_limits<int64_t>::max()) {
                    lb = static_cast<uint64_t>(kv) + 1ULL;
                }
            } else {
                lb = static_cast<uint64_t>(kv);
            }
        } else if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT ||
                   vid == LogicalTypeId::UINTEGER || vid == LogicalTypeId::UBIGINT) {
            const uint64_t kv = ce->value.GetValue<uint64_t>();
            if (kv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                if (strict_gt) {
                    if (kv < static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        lb = kv + 1ULL;
                    }
                } else {
                    lb = kv;
                }
            }
        } else if (vid == LogicalTypeId::HUGEINT) {
            const hugeint_t hv = HugeIntValue::Get(ce->value);
            int64_t kv = 0LL;
            if (Hugeint::TryCast<int64_t>(hv, kv) && kv >= 0LL) {
                if (strict_gt) {
                    if (kv < std::numeric_limits<int64_t>::max()) {
                        lb = static_cast<uint64_t>(kv) + 1ULL;
                    }
                } else {
                    lb = static_cast<uint64_t>(kv);
                }
            }
        } else if (vid == LogicalTypeId::DOUBLE || vid == LogicalTypeId::FLOAT) {
            const double dv = ce->value.GetValue<double>();
            if (std::isfinite(dv) && dv > 0.0 && dv <= 4503599627370496.0) {
                if (strict_gt) {
                    lb = static_cast<uint64_t>(std::floor(dv)) + 1ULL;
                } else {
                    lb = static_cast<uint64_t>(std::ceil(dv));
                }
            }
        }
        if (lb > best_lb) {
            best_lb = lb;
        }
    }
    return best_lb;
}

} // namespace ops_detail

// ============================================================================
// Scan Execution (SEQ_SCAN, DIRECT_STORAGE_SCAN, CHUNK_GET, DUMMY_SCAN,
// EMPTY_RESULT, EXPRESSION_GET)
// ============================================================================

DeviceTable ExecuteScanNode(ExecRuntimeState &state, const ExecNode &node) {
    switch (node.kind) {
    case ExecNodeKind::EMPTY_RESULT:
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);

    case ExecNodeKind::DUMMY_SCAN: {
        DeviceTable tbl;
        tbl.row_count = 1ULL;
        tbl.device_id = state.device_id;
        tbl.bindings = node.output_bindings;
        tbl.columns.reserve(node.output_types.size());
        for (size_t i = 0; i < node.output_types.size(); ++i) {
            Value zero_val = Value::INTEGER(0);
            if (node.output_types[i].id() == LogicalTypeId::BOOLEAN) {
                zero_val = Value::BOOLEAN(false);
            } else if (node.output_types[i].id() == LogicalTypeId::VARCHAR) {
                zero_val = Value("");
            } else if (node.output_types[i].id() != LogicalTypeId::INTEGER) {
                zero_val = Value(node.output_types[i]);
            }
            tbl.columns.push_back(
                MakeConstantColumnOnGpu(zero_val, node.output_types[i], 1ULL, state.device_id));
        }
        return tbl;
    }

    case ExecNodeKind::CHUNK_GET: {
        if (!node.inline_collection) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
        {
            ScopedGpuProfileSpan h2d_span(state.profiler, TENZZA_PROF_SPAN_H2D);
            return UploadCollectionToTable(*node.inline_collection, node.output_bindings,
                                           state.device_id);
        }
    }

    case ExecNodeKind::EXPRESSION_GET: {
        uint64_t repeat_count = 1ULL;
        if (!node.children.empty()) {
            DeviceTable child_tbl = ExecuteExecNode(state, *node.children[0]);
            if (!IsHostBackedTable(child_tbl)) {
                EnsureCompactedOnGpu(child_tbl, state.device_id);
            }
            repeat_count = child_tbl.row_count;
            if (repeat_count == 0ULL) {
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
        }
        ColumnDataCollection coll(state.exec_ctx.client, node.output_types);
        ColumnDataAppendState append_state;
        coll.InitializeAppend(append_state);

        DataChunk dummy_in;
        dummy_in.SetCardinality(1);
        DataChunk row_out;
        row_out.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);

        for (uint64_t rep = 0; rep < repeat_count; ++rep) {
            for (size_t r = 0; r < node.expression_rows.size(); ++r) {
                ExpressionExecutor executor(state.exec_ctx.client);
                for (size_t c = 0; c < node.expression_rows[r].size(); ++c) {
                    CheckNonBinaryCollationOrThrow(*node.expression_rows[r][c]);
                    executor.AddExpression(*node.expression_rows[r][c]);
                }
                row_out.Reset();
                executor.Execute(dummy_in, row_out);
                coll.Append(append_state, row_out);
            }
        }
        {
            ScopedGpuProfileSpan h2d_span(state.profiler, TENZZA_PROF_SPAN_H2D);
            return UploadCollectionToTable(coll, node.output_bindings, state.device_id);
        }
    }

    case ExecNodeKind::DIRECT_STORAGE_SCAN: {
        DeviceTable gpu_resident_table;
        DirectStorageScanTelemetry gpu_tel;
        std::string gpu_err;
        if (ScanDirectExternalStorageToDeviceTable(state, node, gpu_resident_table, &gpu_tel,
                                                   &gpu_err)) {
            return gpu_resident_table;
        }
        vector<LogicalType> out_types = node.direct_storage.output_types;
        if (out_types.empty() && !node.output_types.empty()) {
            out_types = node.output_types;
        }
        ColumnDataCollection scanned(state.exec_ctx.client, out_types);
        DirectStorageScanTelemetry telemetry;
        std::string scan_err;
        if (!ScanDirectExternalStorage(state.exec_ctx.client, node.direct_storage, scanned,
                                       telemetry, scan_err)) {
            throw NotImplementedException("Direct storage GPU scan failed: " + scan_err);
        }
        state.stats.storage_backend = telemetry.backend;
        if (telemetry.used_gpu_codec && telemetry.gpu_decompressed_pages > 0ULL) {
            state.RecordKernelLaunch(telemetry.gpu_decompressed_pages);
        } else {
            state.RecordKernelLaunch(1ULL);
        }
        state.RecordVariant("scan.compressed_fixed", "point_select_fixed");
        if (out_types.empty()) {
            DeviceTable empty_cols_tbl;
            empty_cols_tbl.row_count = telemetry.rows_emitted;
            empty_cols_tbl.device_id = state.device_id;
            empty_cols_tbl.bindings = node.output_bindings;
            return empty_cols_tbl;
        }
        {
            ScopedGpuProfileSpan h2d_span(state.profiler, TENZZA_PROF_SPAN_H2D);
            return UploadCollectionToTable(scanned, node.output_bindings, state.device_id);
        }
    }

    case ExecNodeKind::SEQ_SCAN: {
        if (!node.table_function.function) {
            throw NotImplementedException("TableFunction without scan function is unsupported");
        }
        if (state.use_morsel_pipeline) {
            DeviceTable morsel_out;
            if (TryExecuteMorselScanFilterProjPipeline(state, node, morsel_out)) {
                return morsel_out;
            }
        }

#ifdef TENZZA_PACKED_VARCHAR_130
        {
            DeviceTable store_out;
            if (TryExecuteStoreScanOrFilter(state, node, nullptr, store_out)) {
                return store_out;
            }
            StoreScanSource fb_src;
            if (TryResolveStoreScanSource(state, node, fb_src) && fb_src.dt != nullptr &&
                !fb_src.tz) {
                bool has_physical_col = false;
                for (size_t ci = 0u; ci < node.column_ids.size(); ++ci) {
                    if (!node.column_ids[ci].IsVirtualColumn()) {
                        has_physical_col = true;
                        break;
                    }
                }
                if (has_physical_col) {
                    AddStorageRgScanFallback(1);
                }
            }
        }
#endif

        // Determine scan output chunk types matching DuckDB's PhysicalTableScan conventions.
        vector<LogicalType> scan_types;
        const bool pushdown_proj = node.table_function.projection_pushdown;
        if (!pushdown_proj) {
            scan_types = node.scan_returned_types;
        } else if (!node.projection_ids.empty()) {
            scan_types.reserve(node.projection_ids.size());
            for (size_t i = 0; i < node.projection_ids.size(); ++i) {
                const idx_t rel_idx = node.projection_ids[i];
                const ColumnIndex &ci = node.column_ids[rel_idx];
                if (ci.IsVirtualColumn()) {
                    scan_types.push_back(
                        (i < node.output_types.size()) ? node.output_types[i] : LogicalType::BIGINT);
                } else {
                    scan_types.push_back(node.scan_returned_types[ci.GetPrimaryIndex()]);
                }
            }
        } else {
            scan_types = node.output_types;
        }

        vector<idx_t> proj_for_init = pushdown_proj ? node.projection_ids : vector<idx_t>();
        TableFunctionInitInput init_input(node.bind_data.get(), node.column_ids, proj_for_init,
                                          node.table_filters.get());

        unique_ptr<GlobalTableFunctionState> global_state;
        if (node.table_function.init_global) {
            global_state = node.table_function.init_global(state.exec_ctx.client, init_input);
        }
        unique_ptr<LocalTableFunctionState> local_state;
        if (node.table_function.init_local) {
            local_state =
                node.table_function.init_local(state.exec_ctx, init_input, global_state.get());
        }

        TableFunctionInput tf_input(node.bind_data.get(), local_state.get(), global_state.get());
        ColumnDataCollection scanned(state.exec_ctx.client, scan_types);
        ColumnDataAppendState append_state;
        scanned.InitializeAppend(append_state);

        DataChunk scan_chunk;
        scan_chunk.Initialize(Allocator::Get(state.exec_ctx.client), scan_types);
        while (true) {
            CheckQueryCancelled(state.exec_ctx.client);
            scan_chunk.Reset();
            node.table_function.function(state.exec_ctx.client, tf_input, scan_chunk);
            if (scan_chunk.size() == 0) {
                break;
            }
            scanned.Append(append_state, scan_chunk);
        }

        vector<ColumnBinding> scan_bindings;
        if (scan_types.size() == node.output_bindings.size()) {
            scan_bindings = node.output_bindings;
        } else {
            scan_bindings.reserve(scan_types.size());
            for (idx_t c = 0; c < scan_types.size(); ++c) {
                scan_bindings.push_back(ColumnBinding(node.table_index, c));
            }
        }

        DeviceTable table;
        {
            ScopedGpuProfileSpan h2d_span(state.profiler, TENZZA_PROF_SPAN_H2D);
            table = UploadCollectionToTable(scanned, scan_bindings, state.device_id);
        }

        // Apply any residual table filters that could not be pushed down into the table function.
        if (!node.expressions.empty() && table.row_count > 0ULL) {
            DeviceColumn pred = EvaluateConjunctionOnGpu(state, table, node.expressions,
                                                            ExprLoweringSite::WHERE_FILTER);
            if (pred.IsStoreRef()) {
                EnsureFlatOnGpu(pred, state.device_id);
            }
            DeviceBuffer d_ids(table.row_count * sizeof(uint32_t), state.device_id);
            uint64_t out_n = 0ULL;
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(
                papi.select_nonzero(pred.data.As<uint8_t>(),
                                    pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                    table.row_count, d_ids.As<uint32_t>(), &out_n,
                                    state.device_id),
                "ExecuteScanNode:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            table = GatherTable(table, d_ids.As<int32_t>(), out_n, false, state.device_id);
        }

        // Project requested columns if table_function lacked projection_pushdown or added filter cols.
        if (!pushdown_proj) {
            DeviceTable projected;
            projected.row_count = table.row_count;
            projected.device_id = state.device_id;
            projected.bindings = node.output_bindings;
            projected.columns.reserve(node.column_ids.size());
            for (size_t i = 0; i < node.column_ids.size(); ++i) {
                const idx_t col_id = node.column_ids[i].GetPrimaryIndex();
                projected.columns.push_back(ShareColumn(table.columns[col_id]));
            }
            return projected;
        }
        if (table.columns.size() > node.output_bindings.size()) {
            table.columns.resize(node.output_bindings.size());
            table.bindings = node.output_bindings;
        }
        return table;
    }

    default:
        throw InternalException("ExecuteScanNode called for non-scan node kind");
    }
}

// ============================================================================
// Filter & Projection
// ============================================================================

DeviceTable ExecuteFilterNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (state.use_morsel_pipeline) {
        DeviceTable morsel_out;
        if (TryExecuteMorselScanFilterProjPipeline(state, node, morsel_out)) {
            return morsel_out;
        }
    }
    // F9: Fused QUALIFY ROW_NUMBER() / RANK() / DENSE_RANK() <= K Top-K directly over
    // the WINDOW child's input without materializing wide non-surviving rows.
    if (node.children.size() == 1u && node.children[0] &&
        (node.children[0]->kind == ExecNodeKind::WINDOW ||
         node.children[0]->kind == ExecNodeKind::PROJECTION) &&
        !(state.dag_cte_cache != nullptr &&
          state.dag_cte_cache->FindBinding(*node.children[0]) != nullptr)) {
        DeviceTable qualify_out;
        if (TryExecuteQualifyTopKFilter(state, node, qualify_out)) {
            return qualify_out;
        }
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == ExecNodeKind::SEQ_SCAN) {
        DeviceTable fused_out;
        if (TryExecuteStoreScanOrFilter(state, *node.children[0], &node, fused_out)) {
            return fused_out;
        }
    }
#endif

    // General HAVING COUNT(*) > K / >= K pushdown into grouped aggregation (still applies all
    // residual predicates below on the pruned G output groups for 100% SQL exactness).
    DeviceTable input;
    bool executed_with_having_pushdown = false;
    if (node.children.size() == 1u && node.children[0] && !node.expressions.empty()) {
        if (node.children[0]->kind == ExecNodeKind::AGGREGATE) {
            const ExecNode &agg_child = *node.children[0];
            const uint64_t min_cnt =
                ExtractHavingMinGroupCount(agg_child, nullptr, node.expressions);
            if (min_cnt > 1ULL) {
                GroupedAggExecOptions having_opts;
                having_opts.min_group_count = min_cnt;
                {
                    ScopedGpuProfileNode agg_prof(
                        state.profiler, "AGGREGATE",
                        agg_child.has_estimated_cardinality ? agg_child.estimated_cardinality
                                                            : 0ULL);
                    input = ExecuteAggregateNodeImpl(state, agg_child, &having_opts);
                    agg_prof.SetRowsOut(input.row_count);
                }
                executed_with_having_pushdown = true;
            }
        } else if (node.children[0]->kind == ExecNodeKind::PROJECTION &&
                   node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
                   node.children[0]->children[0]->kind == ExecNodeKind::AGGREGATE) {
            const ExecNode &proj_child = *node.children[0];
            const ExecNode &agg_child = *proj_child.children[0];
            const uint64_t min_cnt = ExtractHavingMinGroupCount(
                agg_child, &proj_child, node.expressions);
            if (min_cnt > 1ULL) {
                GroupedAggExecOptions having_opts;
                having_opts.min_group_count = min_cnt;
                {
                    ScopedGpuProfileNode proj_prof(
                        state.profiler, "PROJECTION",
                        proj_child.has_estimated_cardinality ? proj_child.estimated_cardinality
                                                             : 0ULL);
                    DeviceTable agg_out;
                    {
                        ScopedGpuProfileNode agg_prof(
                            state.profiler, "AGGREGATE",
                            agg_child.has_estimated_cardinality ? agg_child.estimated_cardinality
                                                                : 0ULL);
                        agg_out = ExecuteAggregateNodeImpl(state, agg_child, &having_opts);
                        agg_prof.SetRowsOut(agg_out.row_count);
                    }
                    input = ExecuteProjectionNodeWithInput(state, proj_child, std::move(agg_out));
                    proj_prof.SetRowsOut(input.row_count);
                }
                executed_with_having_pushdown = true;
            }
        }
    }
    if (!executed_with_having_pushdown) {
        input = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, input);

    auto apply_proj_map = [&](DeviceTable &src) -> DeviceTable {
        if (node.projection_map.empty()) {
            src.bindings = node.output_bindings;
            return std::move(src);
        }
        DeviceTable out;
        out.row_count = src.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        out.has_filter_bitmask = src.has_filter_bitmask;
        if (src.has_filter_bitmask) {
            out.filter_bitmask = std::move(src.filter_bitmask);
            out.has_filter_surviving_count = src.has_filter_surviving_count;
            out.filter_surviving_count = src.filter_surviving_count;
            out.filter_surviving_row_ids = std::move(src.filter_surviving_row_ids);
            src.has_filter_bitmask = false;
            src.has_filter_surviving_count = false;
            src.filter_surviving_count = 0ULL;
        }
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            out.columns.push_back(std::move(src.columns[node.projection_map[i]]));
        }
        return out;
    };

    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (node.expressions.empty()) {
        return apply_proj_map(input);
    }

    // Prune provably redundant `col IS NOT NULL` conjuncts (implied by another strict predicate
    // on the same input column or proven non-null on a flat input column).
    vector<unique_ptr<Expression>> pruned_preds;
    const vector<unique_ptr<Expression>> *active_preds = &node.expressions;
    {
        std::unordered_map<uint64_t, uint64_t> in_bind_to_slot;
        in_bind_to_slot.reserve(input.bindings.size());
        std::vector<uint64_t> in_slot_to_key(input.columns.size(), 0ULL);
        std::unordered_set<uint64_t> all_valid_slots;
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            in_slot_to_key[c] = static_cast<uint64_t>(c);
            if (c < input.bindings.size()) {
                in_bind_to_slot[PackBindingKey(input.bindings[c])] = static_cast<uint64_t>(c);
            }
            if (!input.columns[c].IsStoreRef() && !input.columns[c].has_nulls) {
                all_valid_slots.insert(static_cast<uint64_t>(c));
            }
        }
        pruned_preds.reserve(node.expressions.size());
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                pruned_preds.push_back(node.expressions[i]->Copy());
            }
        }
        PruneRedundantIsNotNullPreds(pruned_preds, in_bind_to_slot, in_slot_to_key,
                                     all_valid_slots);
        if (pruned_preds.empty()) {
            return apply_proj_map(input);
        }
        active_preds = &pruned_preds;
    }

    if (input.has_filter_bitmask) {
        for (size_t i = 0; i < active_preds->size(); ++i) {
            if ((*active_preds)[i] && ExprContainsErrorFunction(*(*active_preds)[i])) {
                EnsureCompactedOnGpu(input, state.device_id);
                break;
            }
        }
        if (input.row_count == 0ULL) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
    }

    bool any_store_ref = false;
    bool any_varchar_ref = false;
    if (node.projection_map.empty()) {
        for (size_t c = 0; c < input.columns.size(); ++c) {
            if (input.columns[c].IsStoreRef()) {
                any_store_ref = true;
                if (input.columns[c].dtype == TENZZA_DTYPE_VARCHAR) {
                    any_varchar_ref = true;
                }
            }
        }
    } else {
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const DeviceColumn &col = input.columns[node.projection_map[i]];
            if (col.IsStoreRef()) {
                any_store_ref = true;
                if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                    any_varchar_ref = true;
                }
            }
        }
    }

    DeviceBuffer d_row_ids;
    bool have_row_ids = false;
    uint64_t surviving = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceBuffer combined_bits;
    bool have_combined_bits = false;
    DeviceColumn pred;
    bool handled_by_cost_ordered = false;

    // Fast 2-column VARCHAR_NATIVE_REF comparison (`colA <cmp> colB`) directly to bitmask
    // with zero flat decompression (works in both Default and DS=1).
    {
        DeviceBuffer direct_vcmp_bits;
        if (TryEvalDirect2ColVarcharCmpBitmaskOnGpu(state, input, *active_preds,
                                                    direct_vcmp_bits)) {
            handled_by_cost_ordered = true;
            if (input.has_filter_bitmask) {
                combined_bits = IntersectBitmasksOnGpu(input.filter_bitmask, direct_vcmp_bits,
                                                       input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
            } else {
                combined_bits = std::move(direct_vcmp_bits);
            }
            have_combined_bits = true;
            const bool try_popcnt_first =
                (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;
            if (!try_popcnt_first ||
                !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count, surviving)) {
                d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                    input.row_count, d_row_ids.As<uint32_t>(),
                                                    &surviving, state.device_id),
                                "ExecuteFilterNode:select_nonzero_direct_vcmp");
                state.RecordKernelLaunch(1ULL);
                have_row_ids = true;
            }
        }
    }

    if (!handled_by_cost_ordered) {
        std::vector<uint64_t> col_est_bytes(input.columns.size(), 0ULL);
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            const DeviceColumn &col = input.columns[c];
            if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                col_est_bytes[c] = col.IsStoreRef()
                                       ? 1073741824ULL
                                       : (col.byte_count + col.row_count * 8ULL);
            } else {
                col_est_bytes[c] = col.row_count * DTypeElementBytes(col.dtype);
            }
        }
        const bool cached_ids_ok =
            input.has_filter_bitmask && input.has_filter_surviving_count &&
            !input.filter_surviving_row_ids.Empty() &&
            input.filter_surviving_count <= input.row_count &&
            input.filter_surviving_count * sizeof(uint32_t) <=
                input.filter_surviving_row_ids.SizeBytes();
        CostOrderedConjResult co = TryEvalCostOrderedConjunctionOnGpu(
            state, input, *active_preds, ExprLoweringSite::WHERE_FILTER, col_est_bytes, nullptr,
            0ULL, input.has_filter_bitmask ? &input.filter_bitmask : nullptr,
            input.has_filter_surviving_count, input.filter_surviving_count,
            cached_ids_ok ? &input.filter_surviving_row_ids : nullptr, false);
        if (co.handled) {
            handled_by_cost_ordered = true;
            if (co.is_row_ids) {
                surviving = co.surviving;
                d_row_ids = std::move(co.d_row_ids);
                have_row_ids = true;
                if (surviving == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                if (surviving == input.row_count) {
                    input.has_filter_bitmask = false;
                    input.filter_bitmask.Reset();
                    input.has_filter_surviving_count = false;
                    input.filter_surviving_count = 0ULL;
                    input.filter_surviving_row_ids.Reset();
                    return apply_proj_map(input);
                }
                if ((any_store_ref && surviving > input.row_count / 4ULL) ||
                    (any_varchar_ref && surviving > kMaxDirectRowIdsCompactVarcharRows)) {
                    DeviceColumn all_true = MakeConstantColumnOnGpu(
                        Value::BOOLEAN(true), LogicalType::BOOLEAN, surviving, state.device_id);
                    DeviceColumn scattered;
                    if (TryScatterBoolMaskOnGpu(all_true, d_row_ids.As<uint32_t>(), surviving,
                                                input.row_count, state.device_id, scattered)) {
                        state.RecordKernelLaunch(1ULL);
                        combined_bits = PackBoolColumnToBitmaskOnGpu(scattered, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        have_combined_bits = true;
                    }
                }
            } else {
                combined_bits = std::move(co.bitmask);
                have_combined_bits = true;
                if (co.has_surviving) {
                    surviving = co.surviving;
                } else if (!TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count,
                                                        surviving)) {
                    d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                    CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_row_ids.As<uint32_t>(),
                                                       &surviving, state.device_id),
                                   "ExecuteFilterNode:select_nonzero_co");
                    state.RecordKernelLaunch(1ULL);
                    have_row_ids = true;
                }
            }
        }
    }

    if (!handled_by_cost_ordered) {
        DeviceBuffer direct_empty_bits;
        DeviceBuffer chunked_filter_bits;
        if (TryEvalSingleVNativeEmptyPredListToBitmask(state, input, *active_preds,
                                                       direct_empty_bits)) {
            if (input.has_filter_bitmask) {
                combined_bits = IntersectBitmasksOnGpu(input.filter_bitmask, direct_empty_bits,
                                                       input.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
            } else {
                combined_bits = std::move(direct_empty_bits);
            }
            have_combined_bits = true;
            const bool try_popcnt_first =
                (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;
            if (!try_popcnt_first ||
                !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count, surviving)) {
                d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                   input.row_count, d_row_ids.As<uint32_t>(),
                                                   &surviving, state.device_id),
                               "ExecuteFilterNode:select_nonzero_direct_empty");
                state.RecordKernelLaunch(1ULL);
                have_row_ids = true;
            }
        } else if (TryEvalChunkedVarcharFilterToBitmask(state, input, *active_preds,
                                                        chunked_filter_bits)) {
            combined_bits = std::move(chunked_filter_bits);
            have_combined_bits = true;
            const bool try_popcnt_first =
                (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;
            if (!try_popcnt_first ||
                !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count, surviving)) {
                d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                    input.row_count, d_row_ids.As<uint32_t>(),
                                                    &surviving, state.device_id),
                                "ExecuteFilterNode:select_nonzero_chunked_filter");
                state.RecordKernelLaunch(1ULL);
                have_row_ids = true;
            }
        } else {
            const bool single_utf8_like =
                (active_preds->size() == 1u && (*active_preds)[0] != nullptr);
            if (single_utf8_like &&
                TryEvalUtf8WildcardLikeOnGpu(state, input, *(*active_preds)[0],
                                             ExprLoweringSite::WHERE_FILTER, pred)) {
                // Evaluated directly via UTF-8 codepoint-aware wildcard matcher.
            } else if (input.has_filter_bitmask) {
                try {
                    pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
                } catch (const OutOfRangeException &) {
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (input.row_count == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
                } catch (const ConversionException &) {
                    EnsureCompactedOnGpu(input, state.device_id);
                    if (input.row_count == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
                }
            } else {
                pred = EvaluateConjunctionOnGpu(state, input, *active_preds,
                                                ExprLoweringSite::WHERE_FILTER);
            }
            if (pred.IsStoreRef()) {
                EnsureFlatOnGpu(pred, state.device_id);
            }

            const bool try_popcnt_first =
                (any_store_ref || any_varchar_ref) && input.row_count >= 262144ULL;
            if (input.has_filter_bitmask) {
                combined_bits =
                    PackAndIntersectBoolWithBitmaskOnGpu(state, pred, input.filter_bitmask);
                have_combined_bits = true;
                if (!try_popcnt_first ||
                    !TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count,
                                                 surviving)) {
                    d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                    CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_row_ids.As<uint32_t>(),
                                                       &surviving, state.device_id),
                                   "ExecuteFilterNode:select_nonzero_masked");
                    state.RecordKernelLaunch(1ULL);
                    have_row_ids = true;
                }
            } else if (try_popcnt_first) {
                combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
                have_combined_bits = true;
                state.RecordKernelLaunch(1ULL);
                if (!TryCountBitmaskSetBitsOnGpu(state, combined_bits, input.row_count,
                                                 surviving)) {
                    d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                    CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                                       input.row_count, d_row_ids.As<uint32_t>(),
                                                       &surviving, state.device_id),
                                   "ExecuteFilterNode:select_nonzero_packed");
                    state.RecordKernelLaunch(1ULL);
                    have_row_ids = true;
                }
            } else {
                d_row_ids.Allocate(input.row_count * sizeof(uint32_t), state.device_id);
                CheckPrimStatus(
                    papi.select_nonzero(pred.data.As<uint8_t>(),
                                        pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                        input.row_count, d_row_ids.As<uint32_t>(), &surviving,
                                        state.device_id),
                    "ExecuteFilterNode:select_nonzero");
                state.RecordKernelLaunch(1ULL);
                have_row_ids = true;
            }
        }
    }

    if (surviving == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (surviving == input.row_count) {
        input.has_filter_bitmask = false;
        input.filter_bitmask.Reset();
        input.has_filter_surviving_count = false;
        input.filter_surviving_count = 0ULL;
        input.filter_surviving_row_ids.Reset();
        return apply_proj_map(input);
    }
    const bool has_mask_for_lazy =
        have_combined_bits || (pred.row_count == input.row_count && pred.dtype == TENZZA_DTYPE_BOOL);
    const uint64_t filter_varchar_lazy_min =
        have_row_ids ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    if (has_mask_for_lazy &&
        ((any_store_ref && surviving > input.row_count / 4ULL) ||
         (any_varchar_ref && surviving > filter_varchar_lazy_min))) {
        if (!have_combined_bits) {
            combined_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
        input.has_filter_bitmask = true;
        input.filter_bitmask = std::move(combined_bits);
        input.has_filter_surviving_count = true;
        input.filter_surviving_count = surviving;
        if (have_row_ids && !d_row_ids.Empty() &&
            d_row_ids.SizeBytes() <= kMaxCachedFilterRowIdsBytes &&
            surviving * sizeof(uint32_t) <= d_row_ids.SizeBytes()) {
            input.filter_surviving_row_ids = std::move(d_row_ids);
        } else {
            input.filter_surviving_row_ids.Reset();
        }
        return apply_proj_map(input);
    }

    if (!have_row_ids) {
        const uint64_t alloc_rows =
            (surviving <= input.row_count) ? std::max<uint64_t>(1ULL, surviving) : input.row_count;
        d_row_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        if (have_combined_bits) {
            CheckPrimStatus(papi.select_nonzero(nullptr, combined_bits.As<uint64_t>(),
                                               input.row_count, d_row_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "ExecuteFilterNode:select_nonzero_masked_compact");
        } else {
            CheckPrimStatus(
                papi.select_nonzero(pred.data.As<uint8_t>(),
                                    pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                    input.row_count, d_row_ids.As<uint32_t>(), &surviving,
                                    state.device_id),
                "ExecuteFilterNode:select_nonzero_compact");
        }
        state.RecordKernelLaunch(1ULL);
    }

    DeviceTable out;
    out.row_count = surviving;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    if (node.projection_map.empty()) {
        out.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            out.columns.push_back(GatherColumn(input.columns[c], d_row_ids.As<int32_t>(),
                                                  surviving, false, state.device_id));
        }
    } else {
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_col = node.projection_map[i];
            out.columns.push_back(GatherColumn(input.columns[src_col], d_row_ids.As<int32_t>(),
                                                  surviving, false, state.device_id));
        }
    }
    return out;
}

namespace ops_detail {

bool RewriteExprForHostBatchSchema(unique_ptr<Expression> &expr_ptr,
                                   const vector<ColumnBinding> &in_bindings,
                                   const vector<LogicalType> &in_types,
                                   std::unordered_map<idx_t, idx_t> &col_to_in_slot,
                                   std::vector<idx_t> &used_input_cols) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        bool found = false;
        idx_t col_idx = 0;
        for (idx_t i = 0; i < in_bindings.size(); ++i) {
            if (in_bindings[i] == cr.binding) {
                col_idx = i;
                found = true;
                break;
            }
        }
        if (!found || col_idx >= in_types.size() || in_types[col_idx] != cr.return_type) {
            return false;
        }
        idx_t slot = 0;
        std::unordered_map<idx_t, idx_t>::const_iterator it = col_to_in_slot.find(col_idx);
        if (it != col_to_in_slot.end()) {
            slot = it->second;
        } else {
            slot = static_cast<idx_t>(used_input_cols.size());
            used_input_cols.push_back(col_idx);
            col_to_in_slot[col_idx] = slot;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(cr.return_type, slot);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        const idx_t col_idx = br.index;
        if (col_idx >= in_types.size() || in_types[col_idx] != br.return_type) {
            return false;
        }
        idx_t slot = 0;
        std::unordered_map<idx_t, idx_t>::const_iterator it = col_to_in_slot.find(col_idx);
        if (it != col_to_in_slot.end()) {
            slot = it->second;
        } else {
            slot = static_cast<idx_t>(used_input_cols.size());
            used_input_cols.push_back(col_idx);
            col_to_in_slot[col_idx] = slot;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(br.return_type, slot);
        return true;
    }
    switch (cls) {
    case ExpressionClass::BOUND_CONSTANT:
    case ExpressionClass::BOUND_CAST:
    case ExpressionClass::BOUND_FUNCTION:
    case ExpressionClass::BOUND_COMPARISON:
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_OPERATOR:
    case ExpressionClass::BOUND_BETWEEN:
    case ExpressionClass::BOUND_CASE:
        break;
    default:
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !RewriteExprForHostBatchSchema(child, in_bindings, in_types, col_to_in_slot,
                                           used_input_cols)) {
            ok = false;
        }
    });
    return ok;
}

} // namespace ops_detail

namespace {

bool RewriteExprForHostBatch(unique_ptr<Expression> &expr_ptr, const DeviceTable &input,
                             std::unordered_map<idx_t, idx_t> &col_to_in_slot,
                             std::vector<idx_t> &used_input_cols) {
    vector<LogicalType> in_types;
    in_types.reserve(input.columns.size());
    for (size_t i = 0; i < input.columns.size(); ++i) {
        in_types.push_back(input.columns[i].logical_type);
    }
    return RewriteExprForHostBatchSchema(expr_ptr, input.bindings, in_types, col_to_in_slot,
                                         used_input_cols);
}

} // namespace

// Evaluates a PROJECTION node directly over a tiny host-resident ColumnDataCollection using
// DuckDB's ExpressionExecutor (zero GPU allocations, zero H2D/D2H transfers).
bool TryExecuteHostProjectionOnCollection(ExecRuntimeState &state, const ExecNode &node,
                                          const ColumnDataCollection &in_coll,
                                          const vector<ColumnBinding> &in_bindings,
                                          ColumnDataCollection &out_collection) {
    if (state.forced_variant == "expr.e3_bytecode_vm" ||
        state.forced_variant == "expr.e4_microtile" ||
        state.forced_variant == "expr.tiny_alu" ||
        state.forced_variant == "expr.e5_jit" ||
        state.forced_variant == "str.s2_flat") {
        return false;
    }
    if (out_collection.ColumnCount() != node.expressions.size() ||
        in_coll.ColumnCount() != in_bindings.size()) {
        return false;
    }

    const vector<LogicalType> &out_types = out_collection.Types();
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (out_types[i] != node.expressions[i]->return_type) {
            return false;
        }
    }

    if (in_coll.Count() == 0u) {
        return true;
    }

    const vector<LogicalType> &src_types = in_coll.Types();
    std::unordered_map<uint64_t, idx_t> bind_to_src_col;
    bind_to_src_col.reserve(in_bindings.size());
    for (size_t i = 0u; i < in_bindings.size(); ++i) {
        bind_to_src_col[PackBindingKey(in_bindings[i])] = static_cast<idx_t>(i);
    }

    // Partition expressions into zero-copy pass-through column refs vs evaluated expressions.
    std::vector<int64_t> passthrough_src(node.expressions.size(), -1LL);
    std::vector<size_t> eval_out_slots;
    std::unordered_map<idx_t, idx_t> col_to_in_slot;
    std::vector<idx_t> used_input_cols;
    vector<unique_ptr<Expression>> rewritten;
    vector<LogicalType> eval_out_types;
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const Expression &e = *node.expressions[i];
        const ExpressionClass cls = e.GetExpressionClass();
        bool is_passthrough = false;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                std::unordered_map<uint64_t, idx_t>::const_iterator it =
                    bind_to_src_col.find(PackBindingKey(cr.binding));
                if (it != bind_to_src_col.end() && src_types[it->second] == out_types[i]) {
                    passthrough_src[i] = static_cast<int64_t>(it->second);
                    is_passthrough = true;
                }
            }
        } else if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < src_types.size() && src_types[br.index] == out_types[i]) {
                passthrough_src[i] = static_cast<int64_t>(br.index);
                is_passthrough = true;
            }
        }
        if (!is_passthrough) {
            unique_ptr<Expression> cp = e.Copy();
            if (!RewriteExprForHostBatchSchema(cp, in_bindings, src_types, col_to_in_slot,
                                               used_input_cols)) {
                return false;
            }
            eval_out_slots.push_back(i);
            eval_out_types.push_back(out_types[i]);
            rewritten.push_back(std::move(cp));
        }
    }

    ColumnDataScanState scan_state;
    in_coll.InitializeScan(scan_state);
    DataChunk src_chunk;
    in_coll.InitializeScanChunk(src_chunk);

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);

    // Zero-ExpressionExecutor fast path for pure column-reference projections.
    if (rewritten.empty()) {
        DataChunk out_chunk;
        out_chunk.InitializeEmpty(out_types);
        while (in_coll.Scan(scan_state, src_chunk)) {
            for (size_t i = 0u; i < node.expressions.size(); ++i) {
                out_chunk.data[i].Reference(src_chunk.data[static_cast<idx_t>(passthrough_src[i])]);
            }
            out_chunk.SetCardinality(src_chunk.size());
            out_collection.Append(append_state, out_chunk);
        }
        return true;
    }

    vector<LogicalType> used_types;
    used_types.reserve(used_input_cols.size());
    for (size_t i = 0u; i < used_input_cols.size(); ++i) {
        used_types.push_back(src_types[used_input_cols[i]]);
    }

    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0u; i < rewritten.size(); ++i) {
        executor.AddExpression(*rewritten[i]);
    }

    DataChunk in_chunk;
    if (!used_types.empty()) {
        in_chunk.InitializeEmpty(used_types);
    }

    DataChunk eval_out_chunk;
    eval_out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), eval_out_types);

    DataChunk combined_chunk;
    combined_chunk.InitializeEmpty(out_types);

    while (in_coll.Scan(scan_state, src_chunk)) {
        if (!used_types.empty()) {
            for (size_t i = 0u; i < used_input_cols.size(); ++i) {
                in_chunk.data[i].Reference(src_chunk.data[used_input_cols[i]]);
            }
        }
        in_chunk.SetCardinality(src_chunk.size());
        eval_out_chunk.Reset();
        executor.Execute(in_chunk, eval_out_chunk);
        state.stats.host_projection_rows += in_chunk.size();
        size_t epos = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (passthrough_src[i] >= 0LL) {
                combined_chunk.data[i].Reference(
                    src_chunk.data[static_cast<idx_t>(passthrough_src[i])]);
            } else {
                combined_chunk.data[i].Reference(eval_out_chunk.data[epos]);
                ++epos;
            }
        }
        combined_chunk.SetCardinality(src_chunk.size());
        out_collection.Append(append_state, combined_chunk);
    }
    return true;
}

// Evaluates a projection directly on host for either:
//  (a) an already host-backed tiny table (any width/expression count, zero GPU roundtrips), or
//  (b) a wide multi-expression projection over a tiny materialized GPU table
//      (`1 <= row_count <= STANDARD_VECTOR_SIZE`, `>= 16` expressions with `>= 8` non-trivial).
bool TryExecuteTinyHostProjectionToCollection(ExecRuntimeState &state, const ExecNode &node,
                                              const DeviceTable &input,
                                              ColumnDataCollection &out_collection) {
    if (IsHostBackedTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        if (!in_coll) {
            return false;
        }
        return TryExecuteHostProjectionOnCollection(state, node, *in_coll, input.bindings,
                                                    out_collection);
    }

    const uint64_t kMaxTinyProjRows = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    if (input.has_filter_bitmask || input.row_count == 0ULL ||
        input.row_count > kMaxTinyProjRows || node.expressions.size() < 16u) {
        return false;
    }
    if (state.forced_variant == "expr.e3_bytecode_vm" ||
        state.forced_variant == "expr.e4_microtile" ||
        state.forced_variant == "expr.tiny_alu" ||
        state.forced_variant == "expr.e5_jit" ||
        state.forced_variant == "str.s2_flat") {
        return false;
    }
    if (out_collection.ColumnCount() != node.expressions.size()) {
        return false;
    }

    const vector<LogicalType> &out_types = out_collection.Types();
    size_t non_trivial_count = 0u;
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        if (out_types[i] != node.expressions[i]->return_type) {
            return false;
        }
        const ExpressionClass cls = node.expressions[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) {
            ++non_trivial_count;
        }
    }
    if (non_trivial_count < 8u) {
        return false;
    }

    std::unordered_map<idx_t, idx_t> col_to_in_slot;
    std::vector<idx_t> used_input_cols;
    vector<unique_ptr<Expression>> rewritten;
    rewritten.reserve(node.expressions.size());
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        unique_ptr<Expression> cp = node.expressions[i]->Copy();
        if (!RewriteExprForHostBatch(cp, input, col_to_in_slot, used_input_cols)) {
            return false;
        }
        rewritten.push_back(std::move(cp));
    }

    vector<LogicalType> in_types;
    in_types.reserve(used_input_cols.size());
    for (size_t i = 0; i < used_input_cols.size(); ++i) {
        in_types.push_back(input.columns[used_input_cols[i]].logical_type);
    }

    DataChunk in_chunk;
    if (!in_types.empty()) {
        in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), in_types);
        for (size_t i = 0; i < used_input_cols.size(); ++i) {
            DownloadColumnToVector(input.columns[used_input_cols[i]], 0ULL, input.row_count,
                                      state.device_id, in_chunk.data[i]);
        }
    }
    in_chunk.SetCardinality(static_cast<idx_t>(input.row_count));

    ExpressionExecutor executor(state.exec_ctx.client);
    for (size_t i = 0; i < rewritten.size(); ++i) {
        executor.AddExpression(*rewritten[i]);
    }

    DataChunk out_chunk;
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    executor.Execute(in_chunk, out_chunk);
    state.stats.host_projection_rows += in_chunk.size();

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);
    out_collection.Append(append_state, out_chunk);
    return true;
}

DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node,
                                              DeviceTable input) {
    const bool input_is_host = IsHostBackedTable(input);
    const bool try_host_proj =
        input_is_host ||
        (!input.has_filter_bitmask && input.row_count > 0ULL &&
         input.row_count <= static_cast<uint64_t>(STANDARD_VECTOR_SIZE) &&
         node.expressions.size() >= 16u);
    if (try_host_proj) {
        vector<LogicalType> proj_types;
        proj_types.reserve(node.expressions.size());
        bool types_ok = true;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                types_ok = false;
                break;
            }
            proj_types.push_back(node.expressions[i]->return_type);
        }
        if (types_ok) {
            shared_ptr<ColumnDataCollection> proj_coll =
                make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, proj_types);
            if (TryExecuteTinyHostProjectionToCollection(state, node, input, *proj_coll)) {
                return MakeHostBackedTable(state, proj_coll, node.output_bindings);
            }
        }
    }

    if (input_is_host) {
        EnsureHostTableUploadedToGpu(state, input);
    }

    if (input.has_filter_bitmask) {
        bool need_compact = false;
        bool has_computed_varchar = false;
        bool has_computed_fixed = false;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            const Expression &e = *node.expressions[i];
            // Compact filtered-out dead rows before evaluating expressions that can throw
            // or fail-closed on invalid/non-1:1 inputs (error(), UPPER/LOWER, non-TRY CAST).
            auto expr_can_trap_dead_row = [](const Expression &root_e) -> bool {
                std::function<bool(const Expression &, int)> walk =
                    [&](const Expression &cur, int depth) -> bool {
                    if (depth > 32) return true;
                    const ExpressionClass cls = cur.GetExpressionClass();
                    if (cls == ExpressionClass::BOUND_FUNCTION) {
                        const auto &fn = cur.Cast<BoundFunctionExpression>();
                        const std::string ln = StringUtil::Lower(fn.function.name);
                        if (ln == "error") {
                            return true;
                        }
                        for (size_t k = 0u; k < fn.children.size(); ++k) {
                            if (fn.children[k] && walk(*fn.children[k], depth + 1)) return true;
                        }
                        return false;
                    }
                    if (cls == ExpressionClass::BOUND_CAST) {
                        const auto &ce = cur.Cast<BoundCastExpression>();
                        if (!ce.try_cast && ce.child &&
                            ce.child->return_type.id() == LogicalTypeId::VARCHAR &&
                            ce.return_type.id() != LogicalTypeId::VARCHAR) {
                            return true;
                        }
                        return ce.child && walk(*ce.child, depth + 1);
                    }
                    if (cls == ExpressionClass::BOUND_CASE) {
                        const auto &cse = cur.Cast<BoundCaseExpression>();
                        for (size_t k = 0u; k < cse.case_checks.size(); ++k) {
                            if ((cse.case_checks[k].when_expr &&
                                 walk(*cse.case_checks[k].when_expr, depth + 1)) ||
                                (cse.case_checks[k].then_expr &&
                                 walk(*cse.case_checks[k].then_expr, depth + 1))) {
                                return true;
                            }
                        }
                        return cse.else_expr && walk(*cse.else_expr, depth + 1);
                    }
                    if (cls == ExpressionClass::BOUND_OPERATOR) {
                        const auto &op = cur.Cast<BoundOperatorExpression>();
                        for (size_t k = 0u; k < op.children.size(); ++k) {
                            if (op.children[k] && walk(*op.children[k], depth + 1)) return true;
                        }
                        return false;
                    }
                    if (cls == ExpressionClass::BOUND_COMPARISON) {
                        const auto &cmp = cur.Cast<BoundComparisonExpression>();
                        return (cmp.left && walk(*cmp.left, depth + 1)) ||
                               (cmp.right && walk(*cmp.right, depth + 1));
                    }
                    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
                        const auto &cj = cur.Cast<BoundConjunctionExpression>();
                        for (size_t k = 0u; k < cj.children.size(); ++k) {
                            if (cj.children[k] && walk(*cj.children[k], depth + 1)) return true;
                        }
                        return false;
                    }
                    return false;
                };
                return walk(root_e, 0);
            };
            if (ExprContainsErrorFunction(e) || expr_can_trap_dead_row(e)) {
                need_compact = true;
                break;
            }
            if (IsComputedVarcharExpr(e, input) || ExprHasComputedVarcharTransform(e, false)) {
                has_computed_varchar = true;
            } else {
                const ExpressionClass ecls = e.GetExpressionClass();
                bool is_direct_ref = false;
                if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                    const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                    idx_t col_idx = 0;
                    if (input.FindColumnByBinding(cr.binding, col_idx) &&
                        col_idx < input.columns.size() &&
                        input.columns[col_idx].logical_type == cr.return_type) {
                        is_direct_ref = true;
                    }
                } else if (ecls == ExpressionClass::BOUND_REF) {
                    const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                    if (br.index < input.columns.size() &&
                        input.columns[br.index].logical_type == br.return_type) {
                        is_direct_ref = true;
                    }
                }
                if (!is_direct_ref && ecls != ExpressionClass::BOUND_CONSTANT) {
                    has_computed_fixed = true;
                }
            }
        }
        // Evaluating computed expressions over an uncompacted masked table wastes memory/compute
        // on filtered-out rows; compact first when selectivity is low (reusing cached row IDs).
        if (!need_compact && (has_computed_varchar || has_computed_fixed) &&
            input.row_count >= 262144ULL) {
            uint64_t surv = 0ULL;
            bool have_surv = false;
            if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) {
                surv = input.filter_surviving_count;
                have_surv = true;
            } else if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count,
                                                   surv)) {
                input.has_filter_surviving_count = true;
                input.filter_surviving_count = surv;
                have_surv = true;
            }
            if (have_surv) {
                const bool under_35pct = (surv * 100ULL < input.row_count * 35ULL);
                if (has_computed_varchar) {
                    if (surv <= 33554432ULL && under_35pct) {
                        need_compact = true;
                    }
                } else if (has_computed_fixed) {
                    bool any_varchar_col = false;
                    for (size_t c = 0u; c < input.columns.size(); ++c) {
                        if (input.columns[c].dtype == TENZZA_DTYPE_VARCHAR) {
                            any_varchar_col = true;
                            break;
                        }
                    }
                    if (!any_varchar_col) {
                        if (under_35pct) {
                            need_compact = true;
                        }
                    } else if (surv <= kLazyVarcharBitmaskMinRows && under_35pct) {
                        need_compact = true;
                    }
                }
            }
        }
        if (need_compact) {
            EnsureCompactedOnGpu(input, state.device_id);
        }
    }

    auto compute_table_scope_key = [](const DeviceTable &tbl) -> uint64_t {
        uint64_t h = 0xCBF29CE484222325ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 0x100000001B3ULL;
        };
        mix(tbl.row_count);
        mix(static_cast<uint64_t>(tbl.columns.size()));
        mix(tbl.has_filter_bitmask ? 1ULL : 0ULL);
        if (tbl.has_filter_bitmask) {
            mix(tbl.filter_bitmask.AllocId());
            mix(tbl.has_filter_surviving_count ? tbl.filter_surviving_count : 0ULL);
        }
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            const DeviceColumn &col = tbl.columns[c];
            mix(static_cast<uint64_t>(col.storage_kind));
            if (col.IsStoreRef()) {
                mix(col.ref_table_hash);
                mix(static_cast<uint64_t>(col.ref_col_idx));
                mix(col.indexed_row_ids.AllocId());
                mix(col.dict_codes.AllocId());
            } else {
                mix(col.data.AllocId());
                mix(col.offsets.AllocId());
                mix(col.lengths.AllocId());
                mix(col.dict_codes.AllocId());
            }
            mix(col.valid_bits.AllocId());
            if (col.valid_bits.Empty() && col.borrowed_valid_bits != nullptr) {
                mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(col.borrowed_valid_bits)));
            }
            if (c < tbl.bindings.size()) {
                mix(PackBindingKey(tbl.bindings[c]));
            }
        }
        return (h == 0ULL) ? 1ULL : h;
    };

    auto eval_proj = [&]() -> DeviceTable {
        DeviceTable out;
        out.row_count = input.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
        ShareFilterBitmaskMeta(input, out);
        out.columns.reserve(node.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        cse_cache.reserve(node.expressions.size());
        const uint64_t plan_table_scope =
            (state.dag_cte_cache != nullptr) ? compute_table_scope_key(input) : 0ULL;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            const Expression &e = *node.expressions[i];
            const ExpressionClass ecls = e.GetExpressionClass();
            if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                idx_t col_idx = 0;
                if (input.FindColumnByBinding(cr.binding, col_idx) &&
                    col_idx < input.columns.size() &&
                    input.columns[col_idx].logical_type == cr.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    DeviceColumn shared = ShareColumn(input.columns[col_idx]);
                    shared.logical_type = cr.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            } else if (ecls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                if (br.index < input.columns.size() &&
                    input.columns[br.index].logical_type == br.return_type) {
                    CheckNonBinaryCollationOrThrow(e);
                    DeviceColumn shared = ShareColumn(input.columns[br.index]);
                    shared.logical_type = br.return_type;
                    out.columns.push_back(std::move(shared));
                    continue;
                }
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            uint64_t plan_cse_key = 0ULL;
            if (cse_ok) {
                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                   CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) {
                    out.columns.push_back(ShareColumn(out.columns[cit->second]));
                    continue;
                }
                if (state.dag_cte_cache != nullptr && plan_table_scope != 0ULL) {
                    plan_cse_key = ComputePlanScopedExprCseKey(e);
                    if (plan_cse_key != 0ULL) {
                        DeviceColumn cached_col;
                        if (state.dag_cte_cache->TryFetchCseColumn(plan_table_scope, plan_cse_key,
                                                                   cached_col, &e) &&
                            cached_col.row_count == input.row_count &&
                            cached_col.logical_type == e.return_type) {
                            const size_t hit_idx = out.columns.size();
                            out.columns.push_back(std::move(cached_col));
                            cse_cache[&e] = hit_idx;
                            continue;
                        }
                    }
                }
            }
            const size_t out_idx = out.columns.size();
            DeviceColumn fast_proj_col;
            if (TryEvalDirect2ColVarcharCmpOnGpu(state, input, e, fast_proj_col) ||
                TryEvalUtf8WildcardLikeOnGpu(state, input, e, ExprLoweringSite::PROJECTION,
                                             fast_proj_col)) {
                out.columns.push_back(std::move(fast_proj_col));
            } else {
                out.columns.push_back(
                    EvaluateExprOnGpu(state, input, e, ExprLoweringSite::PROJECTION));
            }
            if (cse_ok) {
                cse_cache[&e] = out_idx;
                if (state.dag_cte_cache != nullptr && plan_table_scope != 0ULL &&
                    plan_cse_key != 0ULL) {
                    state.dag_cte_cache->StoreCseColumn(plan_table_scope, plan_cse_key,
                                                        out.columns[out_idx], &e);
                }
            }
        }
        return out;
    };

    if (!input.has_filter_bitmask) {
        return eval_proj();
    }
    try {
        return eval_proj();
    } catch (const OutOfRangeException &) {
        EnsureCompactedOnGpu(input, state.device_id);
        return eval_proj();
    } catch (const ConversionException &) {
        EnsureCompactedOnGpu(input, state.device_id);
        return eval_proj();
    }
}

namespace {

struct HostDecompressVerifySpec {
    idx_t base_col;
    bool is_string;
    bool is_unsigned;
    int64_t min_s;
    uint64_t min_u;
    uint64_t max_delta_or_len;

    HostDecompressVerifySpec()
        : base_col(0),
          is_string(false),
          is_unsigned(false),
          min_s(0LL),
          min_u(0ULL),
          max_delta_or_len(0ULL) {}
};

bool ResolveDirectColSlotInBindings(const Expression &expr,
                                    const std::unordered_map<uint64_t, idx_t> &bind_map,
                                    size_t num_cols, idx_t &slot_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, idx_t>::const_iterator it =
            bind_map.find(PackBindingKey(cr.binding));
        if (it == bind_map.end()) {
            return false;
        }
        slot_out = it->second;
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index >= num_cols) {
            return false;
        }
        slot_out = br.index;
        return true;
    }
    return false;
}

bool RewriteOrderExprThroughPassthroughProj(
    unique_ptr<Expression> &expr_ptr,
    const std::unordered_map<uint64_t, idx_t> &inner_bind_map,
    const ExecNode &inner_proj,
    const std::vector<int64_t> &inner_passthrough_base_slot,
    const vector<ColumnBinding> &base_bindings) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        idx_t inner_slot = 0;
        if (!ResolveDirectColSlotInBindings(*expr_ptr, inner_bind_map,
                                            inner_proj.expressions.size(), inner_slot) ||
            inner_slot >= inner_passthrough_base_slot.size() ||
            inner_passthrough_base_slot[inner_slot] < 0LL) {
            return false;
        }
        const idx_t base_slot = static_cast<idx_t>(inner_passthrough_base_slot[inner_slot]);
        if (base_slot >= base_bindings.size()) {
            return false;
        }
        expr_ptr = make_uniq<BoundColumnRefExpression>(expr_ptr->return_type,
                                                       base_bindings[base_slot]);
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && ch &&
            !RewriteOrderExprThroughPassthroughProj(ch, inner_bind_map, inner_proj,
                                                    inner_passthrough_base_slot, base_bindings)) {
            ok = false;
        }
    });
    return ok;
}

bool VerifyHostCompressBounds(const ColumnDataCollection &coll,
                              const std::vector<HostDecompressVerifySpec> &specs) {
    if (specs.empty() || coll.Count() == 0u) {
        return true;
    }
    if (coll.Count() > static_cast<idx_t>(STANDARD_VECTOR_SIZE) || coll.ChunkCount() != 1u) {
        return false;
    }
    ColumnDataScanState scan_state;
    coll.InitializeScan(scan_state);
    DataChunk ch;
    coll.InitializeScanChunk(ch);
    if (!coll.Scan(scan_state, ch)) {
        return false;
    }
    ch.Flatten();
    const idx_t n = ch.size();
    for (size_t s = 0u; s < specs.size(); ++s) {
        const HostDecompressVerifySpec &sp = specs[s];
        if (sp.base_col >= ch.ColumnCount()) {
            return false;
        }
        const Vector &vec = ch.data[sp.base_col];
        const ValidityMask &vm = FlatVector::Validity(vec);
        if (sp.is_string) {
            if (vec.GetType().InternalType() != PhysicalType::VARCHAR) {
                return false;
            }
            const string_t *data = FlatVector::GetData<string_t>(vec);
            for (idx_t r = 0; r < n; ++r) {
                if (vm.RowIsValid(r) && static_cast<uint64_t>(data[r].GetSize()) >
                                            sp.max_delta_or_len) {
                    return false;
                }
            }
            continue;
        }
        const PhysicalType pt = vec.GetType().InternalType();
        if (sp.is_unsigned) {
            for (idx_t r = 0; r < n; ++r) {
                if (!vm.RowIsValid(r)) {
                    continue;
                }
                uint64_t v = 0ULL;
                switch (pt) {
                case PhysicalType::UINT8:
                    v = static_cast<uint64_t>(FlatVector::GetData<uint8_t>(vec)[r]);
                    break;
                case PhysicalType::UINT16:
                    v = static_cast<uint64_t>(FlatVector::GetData<uint16_t>(vec)[r]);
                    break;
                case PhysicalType::UINT32:
                    v = static_cast<uint64_t>(FlatVector::GetData<uint32_t>(vec)[r]);
                    break;
                case PhysicalType::UINT64:
                    v = FlatVector::GetData<uint64_t>(vec)[r];
                    break;
                default:
                    return false;
                }
                if (v < sp.min_u || (v - sp.min_u) > sp.max_delta_or_len) {
                    return false;
                }
            }
        } else {
            for (idx_t r = 0; r < n; ++r) {
                if (!vm.RowIsValid(r)) {
                    continue;
                }
                int64_t v = 0LL;
                switch (pt) {
                case PhysicalType::INT8:
                    v = static_cast<int64_t>(FlatVector::GetData<int8_t>(vec)[r]);
                    break;
                case PhysicalType::INT16:
                    v = static_cast<int64_t>(FlatVector::GetData<int16_t>(vec)[r]);
                    break;
                case PhysicalType::INT32:
                    v = static_cast<int64_t>(FlatVector::GetData<int32_t>(vec)[r]);
                    break;
                case PhysicalType::INT64:
                    v = FlatVector::GetData<int64_t>(vec)[r];
                    break;
                default:
                    return false;
                }
                if (v < sp.min_s ||
                    (static_cast<uint64_t>(v) - static_cast<uint64_t>(sp.min_s)) >
                        sp.max_delta_or_len) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Bypasses redundant CompressedMaterialization `PROJECTION(decompress) -> ORDER_BY/TOP_N ->
// PROJECTION(compress)` roundtrips when the child evaluates to a tiny host-backed wide table
// (e.g. RowID SEMI-join point fetch), while reusing the evaluated child with zero duplicate work
// if the child is GPU-resident or fails exact host range verification.
bool TryExecuteHostCompressSortDecompressBypass(ExecRuntimeState &state,
                                                const ExecNode &outer_proj,
                                                DeviceTable &out_table) {
    if (!state.forced_variant.empty() || outer_proj.children.size() != 1u ||
        !outer_proj.children[0] || outer_proj.expressions.size() < 16u) {
        return false;
    }
    const ExecNode &sort_node = *outer_proj.children[0];
    if ((sort_node.kind != ExecNodeKind::ORDER_BY && sort_node.kind != ExecNodeKind::TOP_N) ||
        !sort_node.projection_map.empty() || sort_node.children.size() != 1u ||
        !sort_node.children[0]) {
        return false;
    }
    const ExecNode &inner_proj = *sort_node.children[0];
    if (inner_proj.kind != ExecNodeKind::PROJECTION || inner_proj.children.size() != 1u ||
        !inner_proj.children[0] ||
        inner_proj.expressions.size() != inner_proj.output_bindings.size() ||
        outer_proj.expressions.size() != outer_proj.output_bindings.size() ||
        outer_proj.expressions.size() != outer_proj.output_types.size()) {
        return false;
    }

    std::unordered_map<uint64_t, idx_t> sort_bind_map;
    sort_bind_map.reserve(sort_node.output_bindings.size());
    for (size_t i = 0u; i < sort_node.output_bindings.size(); ++i) {
        sort_bind_map[PackBindingKey(sort_node.output_bindings[i])] = static_cast<idx_t>(i);
    }
    std::unordered_map<uint64_t, idx_t> inner_bind_map;
    inner_bind_map.reserve(inner_proj.output_bindings.size());
    for (size_t i = 0u; i < inner_proj.output_bindings.size(); ++i) {
        inner_bind_map[PackBindingKey(inner_proj.output_bindings[i])] = static_cast<idx_t>(i);
    }

    // Quick syntactic pre-check BEFORE executing `inner_proj.children[0]` so we only engage on
    // genuine decompress/compress wrappers.
    size_t decompress_pairs = 0u;
    for (size_t i = 0u; i < outer_proj.expressions.size(); ++i) {
        if (!outer_proj.expressions[i]) {
            return false;
        }
        const Expression &oe = *outer_proj.expressions[i];
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const std::string lname =
                StringUtil::Lower(oe.Cast<BoundFunctionExpression>().function.name);
            if (lname.compare(0u, 21u, "__internal_decompress") == 0) {
                ++decompress_pairs;
            } else {
                return false;
            }
        } else if (oe.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
                   oe.GetExpressionClass() != ExpressionClass::BOUND_REF) {
            return false;
        }
    }
    if (decompress_pairs < 4u) {
        return false;
    }

    // Evaluate base child ONCE; if non-host-backed or any check declines, finish normally with it.
    DeviceTable base_tbl = ExecuteExecNode(state, *inner_proj.children[0]);

    auto finish_standard = [&]() -> bool {
        DeviceTable stage1 =
            ExecuteProjectionNodeWithInput(state, inner_proj, std::move(base_tbl));
        DeviceTable stage2 = ExecuteSortOrTopNOnTable(state, sort_node, std::move(stage1));
        out_table = ExecuteProjectionNodeWithInput(state, outer_proj, std::move(stage2));
        return true;
    };

    if (!IsHostBackedTable(base_tbl) ||
        base_tbl.row_count > static_cast<uint64_t>(STANDARD_VECTOR_SIZE)) {
        return finish_standard();
    }
    shared_ptr<ColumnDataCollection> base_coll = GetHostBackedCollection(state, base_tbl);
    if (!base_coll || base_coll->ColumnCount() != base_tbl.bindings.size()) {
        return finish_standard();
    }
    const vector<LogicalType> &base_types = base_coll->Types();
    std::unordered_map<uint64_t, idx_t> base_bind_map;
    base_bind_map.reserve(base_tbl.bindings.size());
    for (size_t i = 0u; i < base_tbl.bindings.size(); ++i) {
        base_bind_map[PackBindingKey(base_tbl.bindings[i])] = static_cast<idx_t>(i);
    }

    std::vector<int64_t> inner_passthrough_base_slot(inner_proj.expressions.size(), -1LL);
    for (size_t i = 0u; i < inner_proj.expressions.size(); ++i) {
        if (!inner_proj.expressions[i]) {
            return finish_standard();
        }
        idx_t bslot = 0;
        if (ResolveDirectColSlotInBindings(*inner_proj.expressions[i], base_bind_map,
                                           base_types.size(), bslot) &&
            base_types[bslot] == inner_proj.expressions[i]->return_type) {
            inner_passthrough_base_slot[i] = static_cast<int64_t>(bslot);
        }
    }

    vector<idx_t> out_pmap;
    out_pmap.reserve(outer_proj.expressions.size());
    std::vector<HostDecompressVerifySpec> verify_specs;
    verify_specs.reserve(decompress_pairs);

    for (size_t i = 0u; i < outer_proj.expressions.size(); ++i) {
        const Expression &oe = *outer_proj.expressions[i];
        CheckNonBinaryCollationOrThrow(oe);
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
            oe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            idx_t inner_slot = 0;
            if (!ResolveDirectColSlotInBindings(oe, sort_bind_map, inner_proj.expressions.size(),
                                                inner_slot) ||
                inner_passthrough_base_slot[inner_slot] < 0LL) {
                return finish_standard();
            }
            const idx_t bslot = static_cast<idx_t>(inner_passthrough_base_slot[inner_slot]);
            if (base_types[bslot] != outer_proj.output_types[i]) {
                return finish_standard();
            }
            out_pmap.push_back(bslot);
            continue;
        }
        const BoundFunctionExpression &ofn = oe.Cast<BoundFunctionExpression>();
        const std::string olname = StringUtil::Lower(ofn.function.name);
        if (olname.compare(0u, 30u, "__internal_decompress_integral") == 0 &&
            ofn.children.size() == 2u && ofn.children[0] && ofn.children[1] &&
            ofn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            idx_t inner_slot = 0;
            if (!ResolveDirectColSlotInBindings(*ofn.children[0], sort_bind_map,
                                                inner_proj.expressions.size(), inner_slot)) {
                return finish_standard();
            }
            const Expression &ie = *inner_proj.expressions[inner_slot];
            if (ie.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
                return finish_standard();
            }
            const BoundFunctionExpression &ifn = ie.Cast<BoundFunctionExpression>();
            const std::string ilname = StringUtil::Lower(ifn.function.name);
            uint64_t max_u = 0ULL;
            if (ilname == "__internal_compress_integral_utinyint") {
                max_u = 255ULL;
            } else if (ilname == "__internal_compress_integral_usmallint") {
                max_u = 65535ULL;
            } else if (ilname == "__internal_compress_integral_uinteger") {
                max_u = 4294967295ULL;
            } else if (ilname == "__internal_compress_integral_ubigint") {
                max_u = std::numeric_limits<uint64_t>::max();
            } else {
                return finish_standard();
            }
            if (ifn.children.size() != 2u || !ifn.children[0] || !ifn.children[1] ||
                ifn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
                ifn.return_type != ofn.children[0]->return_type) {
                return finish_standard();
            }
            const Value &ov = ofn.children[1]->Cast<BoundConstantExpression>().value;
            const Value &iv = ifn.children[1]->Cast<BoundConstantExpression>().value;
            if (ov.IsNull() || iv.IsNull() || ov.type() != iv.type() || ov != iv) {
                return finish_standard();
            }
            idx_t bslot = 0;
            if (!ResolveDirectColSlotInBindings(*ifn.children[0], base_bind_map, base_types.size(),
                                                bslot) ||
                base_types[bslot] != outer_proj.output_types[i] ||
                base_types[bslot] != iv.type()) {
                return finish_standard();
            }
            HostDecompressVerifySpec vs;
            vs.base_col = bslot;
            vs.is_string = false;
            const LogicalTypeId tid = base_types[bslot].id();
            vs.is_unsigned = (tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
                              tid == LogicalTypeId::UINTEGER || tid == LogicalTypeId::UBIGINT);
            if (vs.is_unsigned) {
                vs.min_u = iv.GetValue<uint64_t>();
            } else {
                vs.min_s = iv.GetValue<int64_t>();
            }
            vs.max_delta_or_len = max_u;
            verify_specs.push_back(vs);
            out_pmap.push_back(bslot);
        } else if (olname == "__internal_decompress_string" && ofn.children.size() == 1u &&
                   ofn.children[0]) {
            idx_t inner_slot = 0;
            if (!ResolveDirectColSlotInBindings(*ofn.children[0], sort_bind_map,
                                                inner_proj.expressions.size(), inner_slot)) {
                return finish_standard();
            }
            const Expression &ie = *inner_proj.expressions[inner_slot];
            if (ie.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
                return finish_standard();
            }
            const BoundFunctionExpression &ifn = ie.Cast<BoundFunctionExpression>();
            const std::string ilname = StringUtil::Lower(ifn.function.name);
            uint64_t max_len = 0ULL;
            if (ilname == "__internal_compress_string_utinyint") {
                max_len = 1ULL;
            } else if (ilname == "__internal_compress_string_usmallint") {
                max_len = 2ULL;
            } else if (ilname == "__internal_compress_string_uinteger") {
                max_len = 4ULL;
            } else if (ilname == "__internal_compress_string_ubigint") {
                max_len = 8ULL;
            } else if (ilname == "__internal_compress_string_hugeint") {
                max_len = 16ULL;
            } else {
                return finish_standard();
            }
            if (ifn.children.size() != 1u || !ifn.children[0] ||
                ifn.return_type != ofn.children[0]->return_type) {
                return finish_standard();
            }
            idx_t bslot = 0;
            if (!ResolveDirectColSlotInBindings(*ifn.children[0], base_bind_map, base_types.size(),
                                                bslot) ||
                base_types[bslot] != outer_proj.output_types[i]) {
                return finish_standard();
            }
            HostDecompressVerifySpec vs;
            vs.base_col = bslot;
            vs.is_string = true;
            vs.max_delta_or_len = max_len;
            verify_specs.push_back(vs);
            out_pmap.push_back(bslot);
        } else {
            return finish_standard();
        }
    }

    if (!VerifyHostCompressBounds(*base_coll, verify_specs)) {
        return finish_standard();
    }

    // Rewrite ORDER BY expressions directly onto base_tbl bindings and fuse projection_map.
    ExecNode fused_sort;
    fused_sort.kind = sort_node.kind;
    fused_sort.has_limit = sort_node.has_limit;
    fused_sort.limit_val = sort_node.limit_val;
    fused_sort.has_offset = sort_node.has_offset;
    fused_sort.offset_val = sort_node.offset_val;
    fused_sort.projection_map = std::move(out_pmap);
    fused_sort.output_types = outer_proj.output_types;
    fused_sort.output_bindings = outer_proj.output_bindings;
    fused_sort.orders.reserve(sort_node.orders.size());
    for (size_t k = 0u; k < sort_node.orders.size(); ++k) {
        if (!sort_node.orders[k].expression) {
            return finish_standard();
        }
        ExecOrderSpec ocopy;
        ocopy.type = sort_node.orders[k].type;
        ocopy.null_order = sort_node.orders[k].null_order;
        ocopy.expression = sort_node.orders[k].expression->Copy();
        if (!RewriteOrderExprThroughPassthroughProj(ocopy.expression, inner_bind_map, inner_proj,
                                                    inner_passthrough_base_slot,
                                                    base_tbl.bindings)) {
            return finish_standard();
        }
        fused_sort.orders.push_back(std::move(ocopy));
    }

    out_table = ExecuteSortOrTopNOnTable(state, fused_sort, std::move(base_tbl));
    return true;
}

} // namespace

DeviceTable ExecuteProjectionNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    if (state.use_morsel_pipeline) {
        DeviceTable morsel_out;
        if (TryExecuteMorselScanFilterProjPipeline(state, node, morsel_out)) {
            return morsel_out;
        }
    }
    if (node.is_scalar_subquery_error_guard) {
        DeviceTable guard_out;
        if (TryExecuteScalarSubqueryErrorGuardProjection(state, node, guard_out)) {
            return guard_out;
        }
    }
    DeviceTable bypassed;
    if (TryExecuteHostCompressSortDecompressBypass(state, node, bypassed)) {
        return bypassed;
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    {
        DeviceTable fused_proj;
        if (TryExecuteFusedStoreScanProjection(state, node, fused_proj)) {
            return fused_proj;
        }
    }
    // When a PROJECTION computes a non-passthrough VARCHAR expression (e.g. CASE WHEN) or an
    // error-raising expression directly over a filtered store scan, suppress lazy VARCHAR bitmask
    // emission so the scan compacts surviving rows once instead of scattering/packing/recompacting.
    if (node.children.size() == 1u && node.children[0]) {
        bool proj_prefers_compacted = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                continue;
            }
            const Expression &e = *node.expressions[i];
            if (ExprContainsErrorFunction(e)) {
                proj_prefers_compacted = true;
                break;
            }
            const ExpressionClass ecls = e.GetExpressionClass();
            if (e.return_type.id() == LogicalTypeId::VARCHAR &&
                ecls != ExpressionClass::BOUND_COLUMN_REF &&
                ecls != ExpressionClass::BOUND_REF) {
                proj_prefers_compacted = true;
                break;
            }
        }
        if (proj_prefers_compacted) {
            const ExecNode *child = node.children[0].get();
            DeviceTable store_in;
            bool got_store = false;
            if (child->kind == ExecNodeKind::SEQ_SCAN && child->table_function.function) {
                got_store = TryExecuteStoreScanOrFilter(state, *child, nullptr, store_in,
                                                        /*allow_lazy_varchar_mask=*/false);
            } else if (child->kind == ExecNodeKind::FILTER && child->children.size() == 1u &&
                       child->children[0] &&
                       child->children[0]->kind == ExecNodeKind::SEQ_SCAN &&
                       child->children[0]->table_function.function) {
                got_store = TryExecuteStoreScanOrFilter(state, *child->children[0], child,
                                                        store_in,
                                                        /*allow_lazy_varchar_mask=*/false);
            }
            if (got_store) {
                return ExecuteProjectionNodeWithInput(state, node, std::move(store_in));
            }
        }
    }
#endif
    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    return ExecuteProjectionNodeWithInput(state, node, std::move(input));
}

} // namespace tenzza
} // namespace duckdb
