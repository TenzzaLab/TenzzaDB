// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational execution operators (Part A):
//   Scan, Filter, Projection, Grouped/Ungrouped Aggregate (A0..A8),
//   Multi-Key Sort & Bounded TopN (SortV2), Limit/Offset, and Distinct.
// Strict -std=c++11.

#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_fragment_executor.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "runtime/tcr_tzdb_resident_scan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex/execution/row_group_pruner.hpp"
#include "tqex_tcr_fused_c_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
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
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

TcrDeviceTable MakeEmptyTableFromSchema(const vector<LogicalType> &types,
                                        const vector<ColumnBinding> &bindings,
                                        int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            throw NotImplementedException("Unsupported column type in empty GPU table: " +
                                          types[i].ToString());
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

const char *AggVariantEnumToId(int32_t variant_enum) {
    switch (variant_enum) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:
        return "agg.a0_tree_rle";
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:
        return "agg.a1_smem_direct";
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:
        return "agg.a2_smem_spill";
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "agg.a3_compressed_preagg";
    case TQEX_GAGG_VARIANT_A4_GLOBAL_HASH:
        return "agg.a4_global_hash";
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED:
        return "agg.a5_radix_partitioned";
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:
        return "agg.a6_sort_radix257";
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:
        return "agg.a7_bloom_topk";
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:
        return "agg.a8_unordered_limit";
    default:
        return "agg.a4_global_hash";
    }
}

const char *AggVariantEnumToFamily(int32_t variant_enum) {
    switch (variant_enum) {
    case TQEX_GAGG_VARIANT_A0_TREE_RLE:
        return "ungrouped_fixed_aggregate";
    case TQEX_GAGG_VARIANT_A1_SMEM_DIRECT:
        return "grouped_fixed_count_topn";
    case TQEX_GAGG_VARIANT_A2_SMEM_SPILL:
        return "grouped_agg_smem_spill";
    case TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "grouped_agg_compressed_preagg";
    case TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED:
        return "grouped_pair_heavy_agg";
    case TQEX_GAGG_VARIANT_A6_SORT_RADIX257:
        return "grouped_agg_sort_radix257";
    case TQEX_GAGG_VARIANT_A7_BLOOM_TOPK:
        return "grouped_agg_bloom_topk";
    case TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT:
        return "grouped_agg_unordered_limit";
    default:
        return "tcr_grouped_aggregate_scan";
    }
}

bool TryParseForcedAggVariant(const std::string &forced, int32_t &out_hint) {
    if (forced == "agg.a0_tree_rle") {
        out_hint = TQEX_GAGG_VARIANT_A0_TREE_RLE;
        return true;
    }
    if (forced == "agg.a1_smem_direct") {
        out_hint = TQEX_GAGG_VARIANT_A1_SMEM_DIRECT;
        return true;
    }
    if (forced == "agg.a2_smem_spill") {
        out_hint = TQEX_GAGG_VARIANT_A2_SMEM_SPILL;
        return true;
    }
    if (forced == "agg.a3_compressed_preagg") {
        out_hint = TQEX_GAGG_VARIANT_A3_COMPRESSED_PREAGG;
        return true;
    }
    if (forced == "agg.a4_global_hash") {
        out_hint = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
        return true;
    }
    if (forced == "agg.a5_radix_partitioned") {
        out_hint = TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
        return true;
    }
    if (forced == "agg.a6_sort_radix257") {
        out_hint = TQEX_GAGG_VARIANT_A6_SORT_RADIX257;
        return true;
    }
    if (forced == "agg.a7_bloom_topk") {
        out_hint = TQEX_GAGG_VARIANT_A7_BLOOM_TOPK;
        return true;
    }
    if (forced == "agg.a8_unordered_limit") {
        out_hint = TQEX_GAGG_VARIANT_A8_UNORDERED_LIMIT;
        return true;
    }
    return false;
}

struct PreparedAggItem {
    TqexGroupAggOpKind agg_op;
    uint32_t value_col_idx;
    bool has_value_col;
    bool has_filter_mask;
    uint8_t decimal_post_scale;
    LogicalType return_type;
    TqexTcrDType kernel_out_dtype;
    uint64_t varchar_out_cap;
    TcrDeviceBuffer filter_bitmask;

    PreparedAggItem()
        : agg_op(TQEX_GAGG_OP_COUNT_STAR),
          value_col_idx(0u),
          has_value_col(false),
          has_filter_mask(false),
          decimal_post_scale(0u),
          return_type(LogicalType::BIGINT),
          kernel_out_dtype(TQEX_TCR_I64),
          varchar_out_cap(0ULL) {}
};

// Executes GPU grouped aggregation over `work_table` returning key/agg outputs and rep row IDs.
void RunGroupedAggWithRetry(TcrExecRuntimeState &state, const TcrDeviceTable &work_table,
                            const std::vector<TqexGroupKeySpec> &key_specs,
                            const std::vector<TqexGroupAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TqexTcrDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint, bool materialize_keys,
                            TcrDeviceBuffer &d_rep_row_ids_out,
                            std::vector<TcrDeviceColumn> &out_key_cols,
                            std::vector<TcrDeviceColumn> &out_agg_cols,
                            TqexGroupAggResultDesc &final_res) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggV2()) {
        throw NotImplementedException(
            "Zero-LibTorch grouped_agg_v2 symbol unavailable in libtqex_rocm_fast.so");
    }

    std::vector<TqexTcrColumnView> work_views;
    const TqexTcrTableDesc work_desc = work_table.BuildTableDesc(work_views);

    TqexGroupAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.aggs = agg_specs.empty() ? nullptr : &agg_specs[0];

    const uint64_t max_possible_groups =
        (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, work_table.row_count);
    uint64_t cap_groups =
        (plan.num_keys == 0u)
            ? 1ULL
            : std::min<uint64_t>(max_possible_groups,
                                 std::max<uint64_t>(64ULL, std::min<uint64_t>(work_table.row_count,
                                                                              65536ULL)));

    for (int attempt = 0; attempt < 24; ++attempt) {
        plan.ndv_hint = (attempt > 0) ? cap_groups : 0ULL;
        d_rep_row_ids_out.Allocate(cap_groups * sizeof(uint32_t), state.device_id);

        out_key_cols.clear();
        std::vector<TqexTcrColumnView> out_key_views;
        if (materialize_keys && plan.num_keys > 0u) {
            out_key_cols.reserve(plan.num_keys);
            out_key_views.reserve(plan.num_keys);
            for (uint32_t k = 0u; k < plan.num_keys; ++k) {
                const TcrDeviceColumn &src_k = work_table.columns[key_specs[k].col_idx];
                const uint64_t vcap =
                    (src_k.dtype == TQEX_TCR_VARCHAR)
                        ? std::max<uint64_t>(16ULL, src_k.byte_count)
                        : 0ULL;
                out_key_cols.push_back(AllocateDeviceColumn(src_k.logical_type, src_k.dtype,
                                                            cap_groups, vcap, true,
                                                            state.device_id));
                out_key_views.push_back(out_key_cols.back().MakeMutableView());
            }
        }

        out_agg_cols.clear();
        std::vector<TqexTcrColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs);
        out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a],
                                                        cap_groups, out_agg_varchar_caps[a], true,
                                                        state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }

        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.d_rep_row_ids_out = d_rep_row_ids_out.As<uint32_t>();
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0];

        const int32_t rc =
            api.grouped_agg_v2_eval(&work_desc, &plan, &final_res, state.device_id);
        if (rc == TQEX_GAGG_ERR_BUFFER_TOO_SMALL) {
            uint64_t next_cap = std::max<uint64_t>(cap_groups * 2ULL, final_res.out_num_groups);
            if (next_cap <= cap_groups) {
                next_cap = cap_groups + 1024ULL;
            }
            if (next_cap > max_possible_groups && max_possible_groups > cap_groups) {
                next_cap = max_possible_groups;
            }
            if (next_cap <= cap_groups) {
                ThrowOnGroupedAggV2Status(rc);
            }
            cap_groups = next_cap;
            continue;
        }
        if (rc != TQEX_GAGG_OK) {
            ThrowOnGroupedAggV2Status(rc);
        }

        const uint64_t out_n = final_res.out_num_groups;
        for (size_t k = 0; k < out_key_cols.size(); ++k) {
            out_key_cols[k].row_count = out_n;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
            if (out_key_cols[k].dtype == TQEX_TCR_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
            }
        }
        for (size_t a = 0; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_n;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (out_agg_cols[a].dtype == TQEX_TCR_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
            }
        }

        if (final_res.spill_triggered != 0u) {
            state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        }
        state.RecordVariant(AggVariantEnumToId(final_res.executed_variant),
                            AggVariantEnumToFamily(final_res.executed_variant));
        state.RecordKernelLaunch(1ULL);
        return;
    }

    throw InternalException("Grouped aggregation exceeded maximum buffer resize attempts");
}

} // namespace

// ============================================================================
// Scan Execution (SEQ_SCAN, DIRECT_STORAGE_SCAN, CHUNK_GET, DUMMY_SCAN,
// EMPTY_RESULT, EXPRESSION_GET)
// ============================================================================

TcrDeviceTable ExecuteScanNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    switch (node.kind) {
    case TcrExecNodeKind::EMPTY_RESULT:
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);

    case TcrExecNodeKind::DUMMY_SCAN: {
        TcrDeviceTable tbl;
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

    case TcrExecNodeKind::CHUNK_GET: {
        if (!node.inline_collection) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
        return UploadCollectionToTcrTable(*node.inline_collection, node.output_bindings,
                                          state.device_id);
    }

    case TcrExecNodeKind::EXPRESSION_GET: {
        uint64_t repeat_count = 1ULL;
        if (!node.children.empty()) {
            TcrDeviceTable child_tbl = ExecuteTcrExecNode(state, *node.children[0]);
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
        return UploadCollectionToTcrTable(coll, node.output_bindings, state.device_id);
    }

    case TcrExecNodeKind::DIRECT_STORAGE_SCAN: {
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
            TcrDeviceTable empty_cols_tbl;
            empty_cols_tbl.row_count = telemetry.rows_emitted;
            empty_cols_tbl.device_id = state.device_id;
            empty_cols_tbl.bindings = node.output_bindings;
            return empty_cols_tbl;
        }
        return UploadCollectionToTcrTable(scanned, node.output_bindings, state.device_id);
    }

    case TcrExecNodeKind::SEQ_SCAN: {
        {
            TcrDeviceTable tzdb_gpu_tbl;
            if (TryExecuteTzdbGpuResidentScan(state, node, tzdb_gpu_tbl)) {
                return tzdb_gpu_tbl;
            }
        }
        if (!node.table_function.function) {
            throw NotImplementedException("TableFunction without scan function is unsupported");
        }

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

        TcrDeviceTable table = UploadCollectionToTcrTable(scanned, scan_bindings, state.device_id);

        // Apply any residual table filters that could not be pushed down into the table function.
        if (!node.expressions.empty() && table.row_count > 0ULL) {
            TcrDeviceColumn pred = EvaluateConjunctionOnGpu(state, table, node.expressions,
                                                            ExprLoweringSite::WHERE_FILTER);
            TcrDeviceBuffer d_ids(table.row_count * sizeof(uint32_t), state.device_id);
            uint64_t out_n = 0ULL;
            const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
            CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(),
                                               pred.valid_bits.As<uint64_t>(), table.row_count,
                                               d_ids.As<uint32_t>(), &out_n, state.device_id),
                           "ExecuteScanNode:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            table = GatherTcrTable(table, d_ids.As<int32_t>(), out_n, false, state.device_id);
        }

        // Project requested columns if table_function lacked projection_pushdown or added filter cols.
        if (!pushdown_proj) {
            TcrDeviceTable projected;
            projected.row_count = table.row_count;
            projected.device_id = state.device_id;
            projected.bindings = node.output_bindings;
            projected.columns.reserve(node.column_ids.size());
            for (size_t i = 0; i < node.column_ids.size(); ++i) {
                const idx_t col_id = node.column_ids[i].GetPrimaryIndex();
                projected.columns.push_back(CloneTcrColumn(table.columns[col_id], state.device_id));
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

TcrDeviceTable ExecuteFilterNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);

    auto apply_proj_map = [&](TcrDeviceTable &src) -> TcrDeviceTable {
        if (node.projection_map.empty()) {
            src.bindings = node.output_bindings;
            return std::move(src);
        }
        TcrDeviceTable out;
        out.row_count = src.row_count;
        out.device_id = state.device_id;
        out.bindings = node.output_bindings;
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

    TcrDeviceColumn pred = EvaluateConjunctionOnGpu(state, input, node.expressions,
                                                    ExprLoweringSite::WHERE_FILTER);
    TcrDeviceBuffer d_row_ids(input.row_count * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.valid_bits.As<uint64_t>(),
                                       input.row_count, d_row_ids.As<uint32_t>(), &surviving,
                                       state.device_id),
                   "ExecuteFilterNode:select_nonzero");
    state.RecordKernelLaunch(1ULL);

    TcrDeviceTable out;
    out.row_count = surviving;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    if (node.projection_map.empty()) {
        out.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            out.columns.push_back(GatherTcrColumn(input.columns[c], d_row_ids.As<int32_t>(),
                                                  surviving, false, state.device_id));
        }
    } else {
        out.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_col = node.projection_map[i];
            out.columns.push_back(GatherTcrColumn(input.columns[src_col], d_row_ids.As<int32_t>(),
                                                  surviving, false, state.device_id));
        }
    }
    return out;
}

TcrDeviceTable ExecuteProjectionNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);

    TcrDeviceTable out;
    out.row_count = input.row_count;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(node.expressions.size());
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        out.columns.push_back(
            EvaluateExprOnGpu(state, input, *node.expressions[i], ExprLoweringSite::PROJECTION));
    }
    return out;
}

// ============================================================================
// Grouped / Ungrouped Aggregation (A0..A8) & GPU Deduplication
// ============================================================================

bool TryTzdbMetadataCountStar(TcrExecRuntimeState &state, const TcrExecNode &node,
                              TcrDeviceTable &out_table) {
    if (!node.groups.empty() || node.expressions.size() != 1u || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    if (node.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &agg = node.expressions[0]->Cast<BoundAggregateExpression>();
    const std::string lname = StringUtil::Lower(agg.function.name);
    if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
        !(lname == "count_star" || (lname == "count" && agg.children.empty())) ||
        agg.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    const TcrExecNode &scan_node = *node.children[0];
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data ||
        !scan_node.expressions.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            if (TqexIsReadOnlyCheckpointedTable(state.exec_ctx.client, dt)) {
                tz = TzdbRegistry::Instance().FindForDuckTable(state.exec_ctx.client, dt);
            }
        }
    }
    if (!tz) {
        return false;
    }

    uint64_t matched = 0ULL;
    uint32_t pruned_rgs = tz->rg_count();
    if (!scan_node.table_filters || scan_node.table_filters->filters.empty()) {
        matched = tz->total_rows();
    } else if (scan_node.table_filters->filters.size() == 1u) {
        const auto &tf_entry = *scan_node.table_filters->filters.begin();
        if (tf_entry.first >= scan_node.column_ids.size() ||
            scan_node.column_ids[tf_entry.first].IsVirtualColumn()) {
            return false;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0LL;
        if (!TqexExtractSingleIntFilter(*tf_entry.second, pred_op, cmp_val)) {
            return false;
        }
        RgPredOp rg_op = RG_PRED_UNKNOWN_KEEP;
        if (pred_op == tqex_tcr_fused::PRED_NE) rg_op = RG_PRED_NE;
        else if (pred_op == tqex_tcr_fused::PRED_EQ) rg_op = RG_PRED_EQ;
        else if (pred_op == tqex_tcr_fused::PRED_GT) rg_op = RG_PRED_GT;
        else if (pred_op == tqex_tcr_fused::PRED_LT) rg_op = RG_PRED_LT;
        if (rg_op == RG_PRED_UNKNOWN_KEEP) {
            return false;
        }
        const idx_t col_idx = scan_node.column_ids[tf_entry.first].GetPrimaryIndex();
        if (col_idx >= tz->num_cols()) {
            return false;
        }
        if (!RowGroupPruner::ComputeFilteredCountTzdb(*tz, col_idx, tz->duckdb_types()[col_idx],
                                                      rg_op, cmp_val, matched, pruned_rgs)) {
            return false;
        }
    } else {
        return false;
    }

    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");

    vector<LogicalType> out_types(1u, LogicalType::BIGINT);
    ColumnDataCollection one_row(state.exec_ctx.client, out_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    ch.SetCardinality(1u);
    ch.SetValue(0u, 0u, Value::BIGINT(static_cast<int64_t>(matched)));
    one_row.Append(ch);
    out_table = UploadCollectionToTcrTable(one_row, node.output_bindings, state.device_id);
    return true;
}

#ifdef TQEX_PACKED_VARCHAR_130
bool CseIsSignedFixedInt(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT;
}

bool CseIsFilterFixedType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return CseIsSignedFixedInt(lt) || id == LogicalTypeId::DATE ||
           id == LogicalTypeId::TIMESTAMP || id == LogicalTypeId::TIMESTAMP_TZ;
}

int CseSignedIntWidthRank(LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT: return 1;
    case LogicalTypeId::SMALLINT: return 2;
    case LogicalTypeId::INTEGER: return 4;
    case LogicalTypeId::BIGINT: return 8;
    case LogicalTypeId::HUGEINT: return 16;
    default: return 0;
    }
}

bool CseValueFitsSignedType(const hugeint_t &v, LogicalTypeId id) {
    switch (id) {
    case LogicalTypeId::TINYINT:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int8_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int8_t>::max()));
    case LogicalTypeId::SMALLINT:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int16_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int16_t>::max()));
    case LogicalTypeId::INTEGER:
        return v >= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int32_t>::min())) &&
               v <= Hugeint::Convert(static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
    case LogicalTypeId::BIGINT:
        return v >= Hugeint::Convert(std::numeric_limits<int64_t>::min()) &&
               v <= Hugeint::Convert(std::numeric_limits<int64_t>::max());
    case LogicalTypeId::HUGEINT:
        return true;
    default:
        return false;
    }
}

bool CseExtractTableFilter(const TableFilter &tf, uint32_t col_id, const LogicalType &col_type,
                           std::vector<tqex_gpu_store::TqexGpuMultiAggFilter> &out, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter ||
               CseExtractTableFilter(*opt.child_filter, col_id, col_type, out, depth + 1);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) continue;
            if (!CseExtractTableFilter(*conj.child_filters[i], col_id, col_type, out, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (!CseIsFilterFixedType(col_type)) return false;
    if (tf.filter_type == TableFilterType::IS_NULL ||
        tf.filter_type == TableFilterType::IS_NOT_NULL) {
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = col_id;
        f.pred_op = (tf.filter_type == TableFilterType::IS_NULL)
                        ? tqex_gpu_store::MA_PRED_IS_NULL
                        : tqex_gpu_store::MA_PRED_IS_NOT_NULL;
        f.val = 0LL;
        out.push_back(f);
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cf = tf.Cast<ConstantFilter>();
        int64_t cv = 0LL;
        if (!TqexExtractIntConstant(cf.constant, cv)) return false;
        int32_t op = -1;
        switch (cf.comparison_type) {
        case ExpressionType::COMPARE_EQUAL: op = tqex_gpu_store::MA_PRED_EQ; break;
        case ExpressionType::COMPARE_NOTEQUAL: op = tqex_gpu_store::MA_PRED_NE; break;
        case ExpressionType::COMPARE_LESSTHAN: op = tqex_gpu_store::MA_PRED_LT; break;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_LE; break;
        case ExpressionType::COMPARE_GREATERTHAN: op = tqex_gpu_store::MA_PRED_GT; break;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_GE; break;
        default: return false;
        }
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = col_id;
        f.pred_op = op;
        f.val = cv;
        out.push_back(f);
        return true;
    }
    return false;
}

// General algebraic CSE fast path for ungrouped fixed-column aggregates over resident GPU storage.
// Collapses arbitrary numbers of SUM(scale*col + c) / AVG(scale*col + c) / COUNT(col + c) /
// MIN(col + c) / MAX(col + c) / COUNT(*) referencing the same base integer column(s) into ONE
// genuine GPU scan per base column (strictly zero pre-aggregated metadata or result caching).
bool TryResidentAlgebraicCseUngroupedAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                         TcrDeviceTable &out_table) {
    if (!node.groups.empty() || node.expressions.empty() || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->res_grouped_fixed_multi_agg || !TqexGpuStoreEnabled()) {
        return false;
    }

    // Walk down optional PROJECTION / FILTER chain to a SEQ_SCAN over a read-only DuckTableEntry.
    std::vector<const TcrExecNode *> proj_chain;
    std::vector<const TcrExecNode *> filter_nodes;
    const TcrExecNode *cur = node.children[0].get();
    while (cur != nullptr) {
        if (cur->kind == TcrExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == TcrExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            filter_nodes.push_back(cur);
            cur = cur->children[0].get();
        } else {
            break;
        }
    }
    if (!cur || cur->kind != TcrExecNodeKind::SEQ_SCAN || !cur->bind_data) {
        return false;
    }
    const TcrExecNode &scan_node = *cur;
    std::shared_ptr<TzdbTableHandle> tz_direct =
        GetTzdbHandleFromBindData(scan_node.bind_data.get());
    DuckTableEntry *dt_ptr = nullptr;
    uint64_t total_rows = 0ULL;
    uint64_t th = 0ULL;
    if (tz_direct) {
        total_rows = tz_direct->total_rows();
        th = tz_direct->table_hash();
    } else if (scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) {
            return false;
        }
        dt_ptr = &bind.table.Cast<DuckTableEntry>();
        if (!TqexIsReadOnlyCheckpointedTable(state.exec_ctx.client, *dt_ptr)) {
            return false;
        }
        total_rows = TqexGetTableTotalRows(state.exec_ctx.client, *dt_ptr);
        th = TqexGpuTableHash(*dt_ptr);
    } else {
        return false;
    }
    if (total_rows == 0ULL || total_rows > (1ULL << 30)) {
        return false;
    }

    auto resolve_scan_col = [&](const ColumnIndex &ci, StorageIndex &out_si, uint32_t &out_cidx,
                                LogicalType &out_type) -> bool {
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn()) return false;
        if (tz_direct) {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz_direct->num_cols()) return false;
            out_si = StorageIndex(cidx);
            out_cidx = cidx;
            out_type = tz_direct->duckdb_types()[cidx];
            return true;
        }
        out_si = ResolveLateFetchStorageIndex(*dt_ptr, ci);
        out_cidx = static_cast<uint32_t>(out_si.GetPrimaryIndex());
        out_type = TqexTableColumnLogicalType(*dt_ptr, ci);
        return true;
    };

    // Build binding resolver from SEQ_SCAN up through each PROJECTION layer.
    struct ScanColTarget {
        StorageIndex si;
        uint32_t cidx;
        LogicalType col_type;
    };
    std::unordered_map<uint64_t, ScanColTarget> scan_bindings;
    auto bind_key = [](const ColumnBinding &b) -> uint64_t {
        return (static_cast<uint64_t>(b.table_index) << 32u) |
               static_cast<uint64_t>(b.column_index);
    };
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
        const idx_t cid_slot =
            use_proj_ids
                ? ((i < scan_node.projection_ids.size()) ? scan_node.projection_ids[i]
                                                         : scan_node.column_ids.size())
                : static_cast<idx_t>(i);
        if (cid_slot >= scan_node.column_ids.size()) continue;
        ScanColTarget tgt;
        if (!resolve_scan_col(scan_node.column_ids[cid_slot], tgt.si, tgt.cidx, tgt.col_type)) {
            continue;
        }
        scan_bindings[bind_key(scan_node.output_bindings[i])] = tgt;
    }

    std::unordered_map<uint64_t, const Expression *> proj_expr_map;
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const TcrExecNode *pn = proj_chain[p - 1u];
        if (pn->output_bindings.size() != pn->expressions.size()) return false;
        for (size_t i = 0u; i < pn->output_bindings.size(); ++i) {
            proj_expr_map[bind_key(pn->output_bindings[i])] = pn->expressions[i].get();
        }
    }

    // Recursive affine expression parser: resolves `expr` to `scale * base_col + offset`.
    struct AffineRef {
        bool has_col;
        ScanColTarget col;
        int64_t scale;
        int64_t offset;
        LogicalTypeId narrowest_arith_type;
        bool has_arith;
        AffineRef()
            : has_col(false),
              scale(0LL),
              offset(0LL),
              narrowest_arith_type(LogicalTypeId::HUGEINT),
              has_arith(false) {}
    };

    auto update_narrowest = [](LogicalTypeId cur_t, LogicalTypeId cand_t) -> LogicalTypeId {
        const int r_cur = CseSignedIntWidthRank(cur_t);
        const int r_cand = CseSignedIntWidthRank(cand_t);
        if (r_cand > 0 && (r_cur == 0 || r_cand < r_cur)) {
            return cand_t;
        }
        return cur_t;
    };

    std::function<bool(const Expression &, AffineRef &, int)> parse_affine =
        [&](const Expression &e, AffineRef &out, int depth) -> bool {
        if (depth > 16) return false;
        const ExpressionClass cls = e.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONSTANT) {
            const auto &ce = e.Cast<BoundConstantExpression>();
            int64_t cv = 0LL;
            if (!TqexExtractIntConstant(ce.value, cv)) return false;
            out.has_col = false;
            out.scale = 0LL;
            out.offset = cv;
            return true;
        }
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) return false;
            const uint64_t bk = bind_key(cr.binding);
            auto pit = proj_expr_map.find(bk);
            if (pit != proj_expr_map.end() && pit->second != nullptr) {
                return parse_affine(*pit->second, out, depth + 1);
            }
            auto sit = scan_bindings.find(bk);
            if (sit == scan_bindings.end()) return false;
            if (!CseIsFilterFixedType(sit->second.col_type)) return false;
            out.has_col = true;
            out.col = sit->second;
            out.scale = 1LL;
            out.offset = 0LL;
            return true;
        }
        if (cls == ExpressionClass::BOUND_CAST) {
            const auto &ca = e.Cast<BoundCastExpression>();
            if (ca.try_cast || !ca.child) return false;
            const int src_r = CseSignedIntWidthRank(ca.child->return_type.id());
            const int dst_r = CseSignedIntWidthRank(ca.return_type.id());
            if (src_r == 0 || dst_r < src_r) return false;
            return parse_affine(*ca.child, out, depth + 1);
        }
        if (cls == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e.Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
            if (CseSignedIntWidthRank(fn.return_type.id()) == 0) return false;
            AffineRef lhs, rhs;
            if (!parse_affine(*fn.children[0], lhs, depth + 1) ||
                !parse_affine(*fn.children[1], rhs, depth + 1)) {
                return false;
            }
            const bool is_add = (lname == "+" || lname == "add");
            const bool is_sub = (lname == "-" || lname == "subtract");
            const bool is_mul = (lname == "*" || lname == "multiply");
            if (!is_add && !is_sub && !is_mul) return false;

            if (is_add || is_sub) {
                if (lhs.has_col && rhs.has_col) return false;
                if (!lhs.has_col && !rhs.has_col) return false;
                if (lhs.has_col) {
                    if (!CseIsSignedFixedInt(lhs.col.col_type)) return false;
                    int64_t new_off = 0LL;
                    if (is_add) {
                        if (!TryAddOperator::Operation(lhs.offset, rhs.offset, new_off)) return false;
                    } else {
                        if (!TrySubtractOperator::Operation(lhs.offset, rhs.offset, new_off))
                            return false;
                    }
                    out = lhs;
                    out.offset = new_off;
                    out.has_arith = true;
                    out.narrowest_arith_type =
                        update_narrowest(lhs.narrowest_arith_type, fn.return_type.id());
                    return true;
                } else {
                    if (!CseIsSignedFixedInt(rhs.col.col_type)) return false;
                    int64_t new_scale = rhs.scale;
                    int64_t new_off = 0LL;
                    if (is_add) {
                        if (!TryAddOperator::Operation(lhs.offset, rhs.offset, new_off)) return false;
                    } else {
                        if (!TryMultiplyOperator::Operation(rhs.scale, static_cast<int64_t>(-1),
                                                            new_scale) ||
                            !TrySubtractOperator::Operation(lhs.offset, rhs.offset, new_off)) {
                            return false;
                        }
                    }
                    out = rhs;
                    out.scale = new_scale;
                    out.offset = new_off;
                    out.has_arith = true;
                    out.narrowest_arith_type =
                        update_narrowest(rhs.narrowest_arith_type, fn.return_type.id());
                    return true;
                }
            } else {
                // Multiplication: exactly one side is constant, the other is affine over a column.
                if (lhs.has_col == rhs.has_col) return false;
                const AffineRef &col_side = lhs.has_col ? lhs : rhs;
                const int64_t mul_c = lhs.has_col ? rhs.offset : lhs.offset;
                if (!CseIsSignedFixedInt(col_side.col.col_type)) return false;
                int64_t new_scale = 0LL;
                int64_t new_off = 0LL;
                if (!TryMultiplyOperator::Operation(col_side.scale, mul_c, new_scale) ||
                    !TryMultiplyOperator::Operation(col_side.offset, mul_c, new_off)) {
                    return false;
                }
                out = col_side;
                out.scale = new_scale;
                out.offset = new_off;
                out.has_arith = true;
                out.narrowest_arith_type =
                    update_narrowest(col_side.narrowest_arith_type, fn.return_type.id());
                return true;
            }
        }
        return false;
    };

    // Parse filters from SEQ_SCAN table_filters and any stacked FILTER nodes.
    std::vector<tqex_gpu_store::TqexGpuMultiAggFilter> ma_filters;
    std::vector<GpuFixedCompColSpec> req_cols;
    std::unordered_map<uint32_t, bool> req_seen;
    auto add_req_col = [&](const StorageIndex &si, const LogicalType &lt) {
        const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
        if (req_seen.find(cidx) == req_seen.end()) {
            req_seen[cidx] = true;
            req_cols.push_back(GpuFixedCompColSpec(si, lt));
        }
    };

    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second) continue;
            const idx_t tf_slot = it->first;
            if (tf_slot >= scan_node.column_ids.size() ||
                scan_node.column_ids[tf_slot].IsVirtualColumn()) {
                return false;
            }
            StorageIndex fsi;
            uint32_t fcidx = 0u;
            LogicalType ftype;
            if (!resolve_scan_col(scan_node.column_ids[tf_slot], fsi, fcidx, ftype)) {
                return false;
            }
            if (!CseExtractTableFilter(*it->second, fcidx, ftype, ma_filters, 0)) {
                return false;
            }
            add_req_col(fsi, ftype);
        }
    }

    std::function<bool(const Expression &, int)> parse_filter_expr =
        [&](const Expression &e, int depth) -> bool {
        if (depth > 8) return false;
        const ExpressionClass cls = e.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONJUNCTION) {
            const auto &conj = e.Cast<BoundConjunctionExpression>();
            if (conj.type != ExpressionType::CONJUNCTION_AND) return false;
            for (size_t i = 0u; i < conj.children.size(); ++i) {
                if (!conj.children[i] || !parse_filter_expr(*conj.children[i], depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        if (cls == ExpressionClass::BOUND_OPERATOR) {
            const auto &op = e.Cast<BoundOperatorExpression>();
            if ((op.type == ExpressionType::OPERATOR_IS_NULL ||
                 op.type == ExpressionType::OPERATOR_IS_NOT_NULL) &&
                op.children.size() == 1u && op.children[0]) {
                AffineRef ar;
                if (!parse_affine(*op.children[0], ar, 0) || !ar.has_col || ar.has_arith) {
                    return false;
                }
                tqex_gpu_store::TqexGpuMultiAggFilter f;
                f.col_id = ar.col.cidx;
                f.pred_op = (op.type == ExpressionType::OPERATOR_IS_NULL)
                                ? tqex_gpu_store::MA_PRED_IS_NULL
                                : tqex_gpu_store::MA_PRED_IS_NOT_NULL;
                f.val = 0LL;
                ma_filters.push_back(f);
                add_req_col(ar.col.si, ar.col.col_type);
                return true;
            }
            return false;
        }
        if (cls == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = e.Cast<BoundComparisonExpression>();
            if (!cmp.left || !cmp.right) return false;
            AffineRef lr, rr;
            if (!parse_affine(*cmp.left, lr, 0) || !parse_affine(*cmp.right, rr, 0)) {
                return false;
            }
            if (lr.has_col == rr.has_col) return false;
            const bool col_on_left = lr.has_col;
            const AffineRef &col_r = col_on_left ? lr : rr;
            const int64_t cv = col_on_left ? rr.offset : lr.offset;
            if (col_r.has_arith || col_r.scale != 1LL || col_r.offset != 0LL) return false;
            ExpressionType et = cmp.type;
            if (!col_on_left) {
                switch (et) {
                case ExpressionType::COMPARE_LESSTHAN: et = ExpressionType::COMPARE_GREATERTHAN; break;
                case ExpressionType::COMPARE_LESSTHANOREQUALTO: et = ExpressionType::COMPARE_GREATERTHANOREQUALTO; break;
                case ExpressionType::COMPARE_GREATERTHAN: et = ExpressionType::COMPARE_LESSTHAN; break;
                case ExpressionType::COMPARE_GREATERTHANOREQUALTO: et = ExpressionType::COMPARE_LESSTHANOREQUALTO; break;
                default: break;
                }
            }
            int32_t op = -1;
            switch (et) {
            case ExpressionType::COMPARE_EQUAL: op = tqex_gpu_store::MA_PRED_EQ; break;
            case ExpressionType::COMPARE_NOTEQUAL: op = tqex_gpu_store::MA_PRED_NE; break;
            case ExpressionType::COMPARE_LESSTHAN: op = tqex_gpu_store::MA_PRED_LT; break;
            case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_LE; break;
            case ExpressionType::COMPARE_GREATERTHAN: op = tqex_gpu_store::MA_PRED_GT; break;
            case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_GE; break;
            default: return false;
            }
            tqex_gpu_store::TqexGpuMultiAggFilter f;
            f.col_id = col_r.col.cidx;
            f.pred_op = op;
            f.val = cv;
            ma_filters.push_back(f);
            add_req_col(col_r.col.si, col_r.col.col_type);
            return true;
        }
        return false;
    };

    for (size_t fi = 0u; fi < filter_nodes.size(); ++fi) {
        const TcrExecNode *fn = filter_nodes[fi];
        for (size_t ei = 0u; ei < fn->expressions.size(); ++ei) {
            if (!fn->expressions[ei] || !parse_filter_expr(*fn->expressions[ei], 0)) {
                return false;
            }
        }
    }
    if (static_cast<int32_t>(ma_filters.size()) > tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_FILTERS) {
        return false;
    }

    // Parse all N ungrouped aggregates and deduplicate by distinct base column.
    enum CseAggKind { CSE_COUNT_STAR, CSE_COUNT_VAL, CSE_SUM, CSE_AVG, CSE_MIN, CSE_MAX };
    struct CseOutAgg {
        CseAggKind kind;
        size_t base_col_slot;
        int64_t scale;
        int64_t offset;
        LogicalType return_type;
        LogicalTypeId narrowest_arith_type;
        bool check_arith_overflow;
        CseOutAgg()
            : kind(CSE_COUNT_STAR),
              base_col_slot(0u),
              scale(1LL),
              offset(0LL),
              narrowest_arith_type(LogicalTypeId::HUGEINT),
              check_arith_overflow(false) {}
    };
    struct CseBaseColState {
        ScanColTarget col;
        bool need_sum_cnt;
        bool need_min;
        bool need_max;
        hugeint_t sum128;
        int64_t count;
        int64_t min_val;
        int64_t max_val;
        CseBaseColState()
            : need_sum_cnt(false),
              need_min(false),
              need_max(false),
              sum128(0),
              count(0LL),
              min_val(0LL),
              max_val(0LL) {}
    };

    std::vector<CseOutAgg> out_aggs;
    out_aggs.reserve(node.expressions.size());
    std::vector<CseBaseColState> base_cols;
    std::unordered_map<uint32_t, size_t> cidx_to_base;
    bool need_count_star = false;

    auto get_base_slot = [&](const ScanColTarget &t) -> size_t {
        auto it = cidx_to_base.find(t.cidx);
        if (it != cidx_to_base.end()) return it->second;
        const size_t slot = base_cols.size();
        CseBaseColState bs;
        bs.col = t;
        base_cols.push_back(bs);
        cidx_to_base[t.cidx] = slot;
        add_req_col(t.si, t.col_type);
        return slot;
    };

    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(agg.function.name);
        CseOutAgg oa;
        oa.return_type = agg.return_type;
        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            oa.kind = CSE_COUNT_STAR;
            need_count_star = true;
            out_aggs.push_back(oa);
            continue;
        }
        if (agg.children.size() != 1u || !agg.children[0]) return false;
        AffineRef ar;
        if (!parse_affine(*agg.children[0], ar, 0) || !ar.has_col) return false;

        const size_t bslot = get_base_slot(ar.col);
        oa.base_col_slot = bslot;
        oa.scale = ar.scale;
        oa.offset = ar.offset;
        oa.narrowest_arith_type = ar.narrowest_arith_type;
        oa.check_arith_overflow = ar.has_arith;

        if (lname == "count") {
            if (agg.return_type.id() != LogicalTypeId::BIGINT) return false;
            oa.kind = CSE_COUNT_VAL;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            if (!CseIsSignedFixedInt(ar.col.col_type) ||
                agg.return_type.id() != LogicalTypeId::HUGEINT) {
                return false;
            }
            oa.kind = CSE_SUM;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "avg") {
            if (!CseIsSignedFixedInt(ar.col.col_type) ||
                agg.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            oa.kind = CSE_AVG;
            base_cols[bslot].need_sum_cnt = true;
        } else if (lname == "min" || lname == "max") {
            if (ar.scale != 1LL) return false;
            if (ar.offset != 0LL && !CseIsSignedFixedInt(ar.col.col_type)) return false;
            if (!CseIsFilterFixedType(agg.return_type)) return false;
            oa.kind = (lname == "min") ? CSE_MIN : CSE_MAX;
            if (oa.kind == CSE_MIN) base_cols[bslot].need_min = true;
            else base_cols[bslot].need_max = true;
        } else {
            return false;
        }
        if (oa.check_arith_overflow) {
            base_cols[bslot].need_min = true;
            base_cols[bslot].need_max = true;
        }
        out_aggs.push_back(oa);
    }

    if (base_cols.empty() && !need_count_star) {
        return false;
    }
    // Only dispatch here when at least one base column or filter is resident/loadable; avoid
    // interfering with pure COUNT(*) (handled by TryTzdbMetadataCountStar or standard scan).
    if (req_cols.empty()) {
        return false;
    }

    if (tz_direct) {
        for (size_t i = 0u; i < req_cols.size(); ++i) {
            if (!EnsureGpuTzdbFixedCompColumn(
                    *tz_direct, th, static_cast<uint32_t>(req_cols[i].col_idx.GetPrimaryIndex()),
                    store)) {
                return false;
            }
        }
    } else if (req_cols.size() == 1u) {
        if (!EnsureGpuFixedCompColumn(state.exec_ctx.client, *dt_ptr, th, total_rows,
                                      req_cols[0].col_idx, req_cols[0].col_type, store)) {
            return false;
        }
    } else {
        if (!EnsureGpuFixedCompColumns(state.exec_ctx.client, *dt_ptr, th, total_rows, req_cols,
                                       store)) {
            return false;
        }
    }

    // Build deduplicated GPU aggregate specs (at most 3 slots per distinct base column instead of N).
    struct GpuAggJob {
        tqex_gpu_store::TqexGpuMultiAggSpec spec;
        int kind_tag; // 0=count_star, 1=sum_cnt, 2=min, 3=max
        size_t base_slot;
    };
    std::vector<GpuAggJob> gpu_jobs;
    if (need_count_star) {
        GpuAggJob j;
        std::memset(&j.spec, 0, sizeof(j.spec));
        j.spec.kind = tqex_gpu_store::MA_AGG_COUNT_STAR;
        j.spec.col_id = tqex_gpu_store::kNoCol;
        j.kind_tag = 0;
        j.base_slot = 0u;
        gpu_jobs.push_back(j);
    }
    for (size_t b = 0u; b < base_cols.size(); ++b) {
        if (base_cols[b].need_sum_cnt) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = CseIsSignedFixedInt(base_cols[b].col.col_type)
                              ? tqex_gpu_store::MA_AGG_SUM_I64
                              : tqex_gpu_store::MA_AGG_COUNT_NONNULL;
            j.spec.col_id = base_cols[b].col.cidx;
            j.kind_tag = 1;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
        if (base_cols[b].need_min) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = tqex_gpu_store::MA_AGG_MIN_I64;
            j.spec.col_id = base_cols[b].col.cidx;
            j.spec.aux_op = tqex_gpu_store::MA_KEY_IDENTITY;
            j.kind_tag = 2;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
        if (base_cols[b].need_max) {
            GpuAggJob j;
            std::memset(&j.spec, 0, sizeof(j.spec));
            j.spec.kind = tqex_gpu_store::MA_AGG_MAX_I64;
            j.spec.col_id = base_cols[b].col.cidx;
            j.spec.aux_op = tqex_gpu_store::MA_KEY_IDENTITY;
            j.kind_tag = 3;
            j.base_slot = b;
            gpu_jobs.push_back(j);
        }
    }

    int64_t matched_rows = 0LL;
    static const size_t kMaxBatchAggs =
        static_cast<size_t>(tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS);
    for (size_t off = 0u; off < gpu_jobs.size(); off += kMaxBatchAggs) {
        const size_t bn = std::min<size_t>(kMaxBatchAggs, gpu_jobs.size() - off);
        tqex_gpu_store::TqexGpuMultiAggSpec batch_specs[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS];
        uint64_t out_lo[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS] = {0};
        int64_t out_hi[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS] = {0};
        int64_t out_cnt[tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_AGGS] = {0};
        for (size_t i = 0u; i < bn; ++i) {
            batch_specs[i] = gpu_jobs[off + i].spec;
        }
        int out_groups = 0;
        const int rc = store->res_grouped_fixed_multi_agg(
            th, total_rows, ma_filters.empty() ? nullptr : ma_filters.data(),
            static_cast<int>(ma_filters.size()), nullptr, 0, batch_specs, static_cast<int>(bn),
            nullptr, nullptr, out_lo, out_hi, out_cnt, 1, &out_groups);
        if (rc != 0 || out_groups != 1) {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        for (size_t i = 0u; i < bn; ++i) {
            const GpuAggJob &j = gpu_jobs[off + i];
            if (j.kind_tag == 0) {
                matched_rows = out_cnt[i];
            } else if (j.kind_tag == 1) {
                base_cols[j.base_slot].sum128.lower = out_lo[i];
                base_cols[j.base_slot].sum128.upper = out_hi[i];
                base_cols[j.base_slot].count = out_cnt[i];
            } else if (j.kind_tag == 2) {
                int64_t mv = 0LL;
                std::memcpy(&mv, &out_lo[i], sizeof(int64_t));
                base_cols[j.base_slot].min_val = mv;
                if (!base_cols[j.base_slot].need_sum_cnt) {
                    base_cols[j.base_slot].count = out_cnt[i];
                }
            } else if (j.kind_tag == 3) {
                int64_t xv = 0LL;
                std::memcpy(&xv, &out_lo[i], sizeof(int64_t));
                base_cols[j.base_slot].max_val = xv;
                if (!base_cols[j.base_slot].need_sum_cnt) {
                    base_cols[j.base_slot].count = out_cnt[i];
                }
            }
        }
    }

    // Derive all N SQL aggregate outputs in exact 128-bit arithmetic with strict overflow & NULL
    // verification.
    vector<Value> final_vals;
    final_vals.reserve(out_aggs.size());
    for (size_t a = 0u; a < out_aggs.size(); ++a) {
        const CseOutAgg &oa = out_aggs[a];
        if (oa.kind == CSE_COUNT_STAR) {
            final_vals.push_back(Value::BIGINT(matched_rows));
            continue;
        }
        const CseBaseColState &bs = base_cols[oa.base_col_slot];
        if (bs.count > 0LL && oa.check_arith_overflow) {
            hugeint_t lo_v, hi_v;
            if (!Hugeint::TryMultiply(Hugeint::Convert(oa.scale), Hugeint::Convert(bs.min_val),
                                      lo_v) ||
                !Hugeint::TryAddInPlace(lo_v, Hugeint::Convert(oa.offset)) ||
                !Hugeint::TryMultiply(Hugeint::Convert(oa.scale), Hugeint::Convert(bs.max_val),
                                      hi_v) ||
                !Hugeint::TryAddInPlace(hi_v, Hugeint::Convert(oa.offset)) ||
                !CseValueFitsSignedType(lo_v, oa.narrowest_arith_type) ||
                !CseValueFitsSignedType(hi_v, oa.narrowest_arith_type)) {
                return false;
            }
        }

        if (oa.kind == CSE_COUNT_VAL) {
            final_vals.push_back(Value::BIGINT(bs.count));
            continue;
        }
        if (bs.count == 0LL) {
            final_vals.push_back(Value(oa.return_type));
            continue;
        }
        if (oa.kind == CSE_SUM || oa.kind == CSE_AVG) {
            hugeint_t scaled_sum;
            hugeint_t off_term;
            if (!Hugeint::TryMultiply(Hugeint::Convert(oa.scale), bs.sum128, scaled_sum) ||
                !Hugeint::TryMultiply(Hugeint::Convert(oa.offset), Hugeint::Convert(bs.count),
                                      off_term) ||
                !Hugeint::TryAddInPlace(scaled_sum, off_term)) {
                return false;
            }
            if (oa.kind == CSE_SUM) {
                final_vals.push_back(Value::HUGEINT(scaled_sum));
            } else {
                const double avg_v =
                    Hugeint::Cast<double>(scaled_sum) / static_cast<double>(bs.count);
                final_vals.push_back(Value::DOUBLE(avg_v));
            }
        } else {
            const int64_t raw_ext = (oa.kind == CSE_MIN) ? bs.min_val : bs.max_val;
            int64_t shifted = raw_ext;
            if (oa.offset != 0LL && !TryAddOperator::Operation(raw_ext, oa.offset, shifted)) {
                return false;
            }
            switch (oa.return_type.id()) {
            case LogicalTypeId::TINYINT:
                final_vals.push_back(Value::TINYINT(NumericCast<int8_t>(shifted)));
                break;
            case LogicalTypeId::SMALLINT:
                final_vals.push_back(Value::SMALLINT(NumericCast<int16_t>(shifted)));
                break;
            case LogicalTypeId::INTEGER:
                final_vals.push_back(Value::INTEGER(NumericCast<int32_t>(shifted)));
                break;
            case LogicalTypeId::BIGINT:
                final_vals.push_back(Value::BIGINT(shifted));
                break;
            case LogicalTypeId::DATE:
                final_vals.push_back(Value::DATE(date_t(NumericCast<int32_t>(shifted))));
                break;
            case LogicalTypeId::TIMESTAMP:
                final_vals.push_back(Value::TIMESTAMP(timestamp_t(shifted)));
                break;
            case LogicalTypeId::TIMESTAMP_TZ:
                final_vals.push_back(Value::TIMESTAMPTZ(timestamp_tz_t(shifted)));
                break;
            default:
                return false;
            }
        }
    }

    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    ColumnDataCollection one_row(state.exec_ctx.client, node.output_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    ch.SetCardinality(1u);
    for (size_t a = 0u; a < final_vals.size(); ++a) {
        ch.SetValue(a, 0u, final_vals[a]);
    }
    one_row.Append(ch);
    out_table = UploadCollectionToTcrTable(one_row, node.output_bindings, state.device_id);
    return true;
}
#endif

TcrDeviceTable ExecuteAggregateNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    {
        TcrDeviceTable meta_out;
        if (TryTzdbMetadataCountStar(state, node, meta_out)) {
            return meta_out;
        }
#ifdef TQEX_PACKED_VARCHAR_130
        if (TryResidentAlgebraicCseUngroupedAgg(state, node, meta_out)) {
            return meta_out;
        }
        if (TryExecuteGpuLocalDictGroupedCount(state, node, meta_out)) {
            return meta_out;
        }
        if (TryExecuteGpuFilteredResidentGroupedAgg(state, node, meta_out)) {
            return meta_out;
        }
#endif
    }
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);

    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();
    if (num_keys > TQEX_GROUPED_AGG_MAX_KEYS ||
        (num_keys > 0 && num_aggs > TQEX_GROUPED_AGG_MAX_AGGS)) {
        throw NotImplementedException("Aggregate exceeds GPU key/aggregate slot limit (16)");
    }

    // Grouped aggregation over 0 input rows always produces 0 output rows.
    if (num_keys > 0 && input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    // Build working GPU table holding pre-evaluated group keys and aggregate inputs.
    TcrDeviceTable work_table;
    work_table.row_count = input.row_count;
    work_table.device_id = state.device_id;

    std::vector<TqexGroupKeySpec> key_specs;
    key_specs.reserve(num_keys);
    for (size_t k = 0; k < num_keys; ++k) {
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        TcrDeviceColumn key_col =
            EvaluateExprOnGpu(state, input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY);
        TqexGroupKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(work_table.columns.size());
        work_table.columns.push_back(std::move(key_col));
        key_specs.push_back(ks);
    }

    std::vector<PreparedAggItem> items;
    const bool synthetic_count = (num_aggs == 0);
    items.reserve(synthetic_count ? 1u : num_aggs);

    if (synthetic_count) {
        PreparedAggItem dummy;
        dummy.agg_op = TQEX_GAGG_OP_COUNT_STAR;
        dummy.return_type = LogicalType::BIGINT;
        dummy.kernel_out_dtype = TQEX_TCR_I64;
        items.push_back(std::move(dummy));
    } else {
        for (size_t a = 0; a < num_aggs; ++a) {
            if (node.expressions[a]->GetExpressionClass() !=
                ExpressionClass::BOUND_AGGREGATE) {
                throw InternalException("Non-aggregate expression inside AGGREGATE node");
            }
            const BoundAggregateExpression &agg =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(agg);
            if (agg.order_bys && !agg.order_bys->orders.empty()) {
                throw NotImplementedException("Ordered aggregate expressions are unsupported");
            }

            const std::string lname = StringUtil::Lower(agg.function.name);
            const bool is_distinct = agg.IsDistinct();
            PreparedAggItem item;
            item.return_type = agg.return_type;

            if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
                item.agg_op = TQEX_GAGG_OP_COUNT_STAR;
                item.kernel_out_dtype = TQEX_TCR_I64;
            } else if (lname == "count") {
                item.agg_op = is_distinct ? TQEX_GAGG_OP_COUNT_DISTINCT : TQEX_GAGG_OP_COUNT;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_I64;
            } else if (lname == "sum" || lname == "sum_no_overflow" || lname == "fsum") {
                if (is_distinct) {
                    throw NotImplementedException("SUM(DISTINCT) is unsupported on GPU");
                }
                item.has_value_col = true;
                if (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                    agg.return_type.id() == LogicalTypeId::FLOAT) {
                    item.agg_op = TQEX_GAGG_OP_SUM_F64;
                    item.kernel_out_dtype = TQEX_TCR_F64;
                } else {
                    item.agg_op = TQEX_GAGG_OP_SUM_I128;
                    item.kernel_out_dtype = TQEX_TCR_I128;
                }
            } else if (lname == "avg") {
                if (is_distinct) {
                    throw NotImplementedException("AVG(DISTINCT) is unsupported on GPU");
                }
                item.agg_op = TQEX_GAGG_OP_AVG;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else if (lname == "min" || lname == "first" || lname == "any_value" ||
                       lname == "arbitrary") {
                item.agg_op = TQEX_GAGG_OP_MIN;
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item.kernel_out_dtype)) {
                    throw NotImplementedException("Unsupported MIN/FIRST return type: " +
                                                  agg.return_type.ToString());
                }
            } else if (lname == "max") {
                item.agg_op = TQEX_GAGG_OP_MAX;
                item.has_value_col = true;
                if (!TryMapLogicalTypeToBridgeDType(agg.return_type, item.kernel_out_dtype)) {
                    throw NotImplementedException("Unsupported MAX return type: " +
                                                  agg.return_type.ToString());
                }
            } else if (lname == "var_samp" || lname == "variance") {
                item.agg_op = TQEX_GAGG_OP_VAR_SAMP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else if (lname == "var_pop") {
                item.agg_op = TQEX_GAGG_OP_VAR_POP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else if (lname == "stddev_samp" || lname == "stddev") {
                item.agg_op = TQEX_GAGG_OP_STDDEV_SAMP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else if (lname == "stddev_pop") {
                item.agg_op = TQEX_GAGG_OP_STDDEV_POP;
                item.has_value_col = true;
                item.kernel_out_dtype = TQEX_TCR_F64;
            } else {
                throw NotImplementedException("Unsupported GPU aggregate function: " +
                                              agg.function.name);
            }

            if (item.has_value_col) {
                if (agg.children.empty()) {
                    throw InternalException("Aggregate missing required input child expression");
                }
                TcrDeviceColumn val_col = EvaluateExprOnGpu(state, input, *agg.children[0],
                                                            ExprLoweringSite::AGG_INPUT);
                const LogicalType &val_ltype = agg.children[0]->return_type;
                if (val_ltype.id() == LogicalTypeId::DECIMAL) {
                    const uint8_t dec_s = DecimalType::GetScale(val_ltype);
                    if (item.agg_op == TQEX_GAGG_OP_AVG && dec_s > 0u) {
                        item.decimal_post_scale = dec_s;
                    } else if ((item.agg_op == TQEX_GAGG_OP_SUM_F64 ||
                                item.agg_op == TQEX_GAGG_OP_VAR_SAMP ||
                                item.agg_op == TQEX_GAGG_OP_VAR_POP ||
                                item.agg_op == TQEX_GAGG_OP_STDDEV_SAMP ||
                                item.agg_op == TQEX_GAGG_OP_STDDEV_POP) &&
                               dec_s > 0u) {
                        val_col = CastColumnOnGpu(state, val_col, LogicalType::DOUBLE);
                    }
                }
                if ((item.agg_op == TQEX_GAGG_OP_MIN || item.agg_op == TQEX_GAGG_OP_MAX) &&
                    val_col.dtype == TQEX_TCR_VARCHAR) {
                    item.varchar_out_cap = std::max<uint64_t>(16ULL, val_col.byte_count);
                }
                item.value_col_idx = static_cast<uint32_t>(work_table.columns.size());
                work_table.columns.push_back(std::move(val_col));
            }

            if (agg.filter) {
                TcrDeviceColumn fcol =
                    EvaluateExprOnGpu(state, input, *agg.filter, ExprLoweringSite::AGG_FILTER);
                if (fcol.dtype != TQEX_TCR_BOOL) {
                    fcol = CastColumnOnGpu(state, fcol, LogicalType::BOOLEAN);
                }
                item.filter_bitmask = PackBoolColumnToBitmaskOnGpu(fcol, state.device_id);
                item.has_filter_mask = true;
            }

            items.push_back(std::move(item));
        }
    }

    // Native grouped_agg requires non-empty input_table->cols even for ungrouped COUNT(*).
    if (work_table.columns.empty()) {
        work_table.columns.push_back(MakeConstantColumnOnGpu(
            Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));
    }

    std::vector<TqexGroupAggSpec> agg_specs;
    std::vector<LogicalType> out_agg_types;
    std::vector<TqexTcrDType> out_agg_dtypes;
    std::vector<uint64_t> out_agg_vcaps;
    agg_specs.reserve(items.size());
    out_agg_types.reserve(items.size());
    out_agg_dtypes.reserve(items.size());
    out_agg_vcaps.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        TqexGroupAggSpec as;
        std::memset(&as, 0, sizeof(as));
        as.agg_op = static_cast<int32_t>(items[i].agg_op);
        as.value_col_idx = items[i].value_col_idx;
        as.distinct_tier_hint = TQEX_GAGG_DISTINCT_AUTO;
        as.has_filter_mask = items[i].has_filter_mask ? 1u : 0u;
        as.d_filter_bitmask_or_null =
            items[i].has_filter_mask ? items[i].filter_bitmask.As<uint64_t>() : nullptr;
        agg_specs.push_back(as);
        out_agg_types.push_back(items[i].return_type);
        out_agg_dtypes.push_back(items[i].kernel_out_dtype);
        out_agg_vcaps.push_back(items[i].varchar_out_cap);
    }

    int32_t variant_hint = TQEX_GAGG_VARIANT_AUTO;
    int32_t parsed_hint = TQEX_GAGG_VARIANT_AUTO;
    if (TryParseForcedAggVariant(state.forced_variant, parsed_hint)) {
        if ((parsed_hint == TQEX_GAGG_VARIANT_A0_TREE_RLE && num_keys > 0) ||
            (parsed_hint != TQEX_GAGG_VARIANT_A0_TREE_RLE && num_keys == 0)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant);
        }
        variant_hint = parsed_hint;
    }

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    if (num_keys == 0u && agg_specs.size() > TQEX_GROUPED_AGG_MAX_AGGS) {
        out_agg_cols.reserve(agg_specs.size());
        for (size_t off = 0u; off < agg_specs.size(); off += TQEX_GROUPED_AGG_MAX_AGGS) {
            const size_t end = std::min(off + static_cast<size_t>(TQEX_GROUPED_AGG_MAX_AGGS),
                                        agg_specs.size());
            std::vector<TqexGroupAggSpec> sub_specs(agg_specs.begin() + off,
                                                    agg_specs.begin() + end);
            std::vector<LogicalType> sub_types(out_agg_types.begin() + off,
                                               out_agg_types.begin() + end);
            std::vector<TqexTcrDType> sub_dtypes(out_agg_dtypes.begin() + off,
                                                 out_agg_dtypes.begin() + end);
            std::vector<uint64_t> sub_vcaps(out_agg_vcaps.begin() + off,
                                            out_agg_vcaps.begin() + end);
            TcrDeviceBuffer sub_rep;
            std::vector<TcrDeviceColumn> sub_key_cols;
            std::vector<TcrDeviceColumn> sub_agg_cols;
            TqexGroupAggResultDesc sub_desc;
            RunGroupedAggWithRetry(state, work_table, key_specs, sub_specs, sub_types, sub_dtypes,
                                   sub_vcaps, variant_hint, true, sub_rep, sub_key_cols,
                                   sub_agg_cols, sub_desc);
            res_desc = sub_desc;
            for (size_t i = 0u; i < sub_agg_cols.size(); ++i) {
                out_agg_cols.push_back(std::move(sub_agg_cols[i]));
            }
        }
    } else {
        RunGroupedAggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types,
                               out_agg_dtypes, out_agg_vcaps, variant_hint, true, d_rep_row_ids,
                               out_key_cols, out_agg_cols, res_desc);
    }

    TcrDeviceTable out;
    out.row_count = res_desc.out_num_groups;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(num_keys + num_aggs);

    for (size_t k = 0; k < out_key_cols.size(); ++k) {
        out.columns.push_back(std::move(out_key_cols[k]));
    }
    if (!synthetic_count) {
        for (size_t a = 0; a < out_agg_cols.size(); ++a) {
            TcrDeviceColumn col = std::move(out_agg_cols[a]);
            if (items[a].decimal_post_scale > 0u) {
                col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            }
            TqexTcrDType target_dt = col.dtype;
            TryMapLogicalTypeToBridgeDType(items[a].return_type, target_dt);
            if (col.dtype != target_dt) {
                col = CastColumnOnGpu(state, col, items[a].return_type);
            } else {
                col.logical_type = items[a].return_type;
            }
            out.columns.push_back(std::move(col));
        }
    }
    return out;
}

TcrDeviceTable DeduplicateTableOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                     const std::vector<idx_t> &key_col_indices) {
    if (input.row_count == 0ULL) {
        TcrDeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = state.device_id;
        empty.bindings = input.bindings;
        empty.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            empty.columns.push_back(AllocateDeviceColumn(
                input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL, true,
                state.device_id));
        }
        return empty;
    }
    if (key_col_indices.empty()) {
        return SliceTcrTable(input, 0ULL, 1ULL, state.device_id);
    }
    if (key_col_indices.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
        throw NotImplementedException("GPU deduplication exceeds 16 key columns");
    }

    std::vector<TqexGroupKeySpec> key_specs;
    key_specs.reserve(key_col_indices.size());
    for (size_t k = 0; k < key_col_indices.size(); ++k) {
        CheckNonBinaryCollationInTypeOrThrow(input.columns[key_col_indices[k]].logical_type);
        TqexGroupKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_col_indices[k]);
        key_specs.push_back(ks);
    }

    std::vector<TqexGroupAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TqexGroupAggSpec));
    agg_specs[0].agg_op = TQEX_GAGG_OP_COUNT_STAR;

    std::vector<LogicalType> agg_types;
    agg_types.push_back(LogicalType::BIGINT);
    std::vector<TqexTcrDType> agg_dtypes;
    agg_dtypes.push_back(TQEX_TCR_I64);
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    RunGroupedAggWithRetry(state, input, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TQEX_GAGG_VARIANT_AUTO, false, d_rep_row_ids, out_key_cols,
                           out_agg_cols, res_desc);

    return GatherTcrTable(input, d_rep_row_ids.As<int32_t>(), res_desc.out_num_groups, false,
                          state.device_id);
}

// ============================================================================
// Multi-Key Sort / Bounded TopN (SortV2), Limit & Distinct
// ============================================================================

TcrDeviceTable ExecuteSortOrTopNNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);

    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    const bool is_topn = (node.kind == TcrExecNodeKind::TOP_N);
    const uint64_t offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : input.row_count;

    if (is_topn && (offset_m >= input.row_count || limit_k == 0ULL)) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    if (node.orders.empty()) {
        if (is_topn) {
            return SliceTcrTable(input, offset_m, limit_k, state.device_id);
        }
        return input;
    }
    if (node.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
        throw NotImplementedException("GPU SortV2 exceeds 16 order-by keys");
    }

    TcrDeviceTable key_table;
    key_table.row_count = input.row_count;
    key_table.device_id = state.device_id;
    std::vector<TqexSortKeySpec> key_specs;
    key_specs.reserve(node.orders.size());

    for (size_t i = 0; i < node.orders.size(); ++i) {
        const TcrExecOrderSpec &ord = node.orders[i];
        CheckNonBinaryCollationOrThrow(*ord.expression);
        TcrDeviceColumn kcol =
            EvaluateExprOnGpu(state, input, *ord.expression, ExprLoweringSite::PROJECTION);
        TqexSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TQEX_TCR_ORDER_DESC : TQEX_TCR_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TQEX_TCR_ORDER_NULLS_LAST;
        } else {
            fl |= TQEX_TCR_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    std::vector<TqexTcrColumnView> key_views;
    const TqexTcrTableDesc key_desc = key_table.BuildTableDesc(key_views);

    // If caller explicitly forced full multi-key sort on a TOP_N plan, run full sort then slice.
    const bool force_full_sort = (state.forced_variant == "sort.v2_multi_key_gpu");
    const bool use_topn_mode = is_topn && !force_full_sort;

    TqexSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn_mode ? 1u : 0u;
    plan.limit_k = use_topn_mode ? limit_k : 0ULL;
    plan.offset_m = use_topn_mode ? offset_m : 0ULL;
    plan.keys = &key_specs[0];

    const uint64_t out_cap =
        use_topn_mode ? std::min<uint64_t>(limit_k, input.row_count - offset_m) : input.row_count;
    TcrDeviceBuffer d_out_ids(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;

    DispatchSortV2MultiKey(key_desc, plan, d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    if (use_topn_mode) {
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    } else {
        state.RecordVariant("sort.v2_multi_key_gpu", "sort_v2_multi_key");
    }
    state.RecordKernelLaunch(1ULL);

    TcrDeviceTable sorted;
    sorted.row_count = out_count;
    sorted.device_id = state.device_id;
    sorted.bindings = node.output_bindings;

    if (node.projection_map.empty()) {
        sorted.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            sorted.columns.push_back(GatherTcrColumn(input.columns[c], d_out_ids.As<int32_t>(),
                                                     out_count, false, state.device_id));
        }
    } else {
        sorted.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_c = node.projection_map[i];
            sorted.columns.push_back(GatherTcrColumn(input.columns[src_c], d_out_ids.As<int32_t>(),
                                                     out_count, false, state.device_id));
        }
    }

    if (is_topn && !use_topn_mode) {
        return SliceTcrTable(sorted, offset_m, limit_k, state.device_id);
    }
    return sorted;
}

TcrDeviceTable ExecuteLimitNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    const uint64_t off = (node.has_offset && node.offset_val > 0LL)
                             ? static_cast<uint64_t>(node.offset_val)
                             : 0ULL;
    const uint64_t lim = (node.has_limit && node.limit_val >= 0LL)
                             ? static_cast<uint64_t>(node.limit_val)
                             : input.row_count;
    return SliceTcrTable(input, off, lim, state.device_id);
}

TcrDeviceTable ExecuteDistinctNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    TcrDeviceTable input = ExecuteTcrExecNode(state, *node.children[0]);
    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    if (node.expressions.empty()) {
        std::vector<idx_t> all_cols;
        all_cols.reserve(input.columns.size());
        for (idx_t c = 0; c < input.columns.size(); ++c) {
            all_cols.push_back(c);
        }
        TcrDeviceTable dedup = DeduplicateTableOnGpu(state, input, all_cols);
        dedup.bindings = node.output_bindings;
        return dedup;
    }

    // Evaluate explicit distinct target expressions into a working key table.
    TcrDeviceTable key_table;
    key_table.row_count = input.row_count;
    key_table.device_id = state.device_id;
    std::vector<TqexGroupKeySpec> key_specs;
    key_specs.reserve(node.expressions.size());
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*node.expressions[i]);
        TcrDeviceColumn kcol =
            EvaluateExprOnGpu(state, input, *node.expressions[i], ExprLoweringSite::GROUP_BY_KEY);
        TqexGroupKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    std::vector<TqexGroupAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TqexGroupAggSpec));
    agg_specs[0].agg_op = TQEX_GAGG_OP_COUNT_STAR;

    std::vector<LogicalType> agg_types;
    agg_types.push_back(LogicalType::BIGINT);
    std::vector<TqexTcrDType> agg_dtypes;
    agg_dtypes.push_back(TQEX_TCR_I64);
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    TcrDeviceBuffer d_rep_row_ids;
    std::vector<TcrDeviceColumn> out_key_cols;
    std::vector<TcrDeviceColumn> out_agg_cols;
    TqexGroupAggResultDesc res_desc;
    RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                           agg_vcaps, TQEX_GAGG_VARIANT_AUTO, false, d_rep_row_ids, out_key_cols,
                           out_agg_cols, res_desc);

    TcrDeviceTable out = GatherTcrTable(input, d_rep_row_ids.As<int32_t>(),
                                        res_desc.out_num_groups, false, state.device_id);
    out.bindings = node.output_bindings;
    return out;
}

} // namespace tqex
} // namespace duckdb
