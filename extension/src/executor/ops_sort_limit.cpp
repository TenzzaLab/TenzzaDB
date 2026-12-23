// SPDX-License-Identifier: Apache-2.0
// Multi-key Sort, bounded Top-N, Limit/Offset, and Distinct operators (SortV2 + tiny host sort).
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_distinct_limit_stream.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/dict_propagation.hpp"
#include "planner/gpu_cost_model.hpp"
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

namespace {

// Detects unordered LIMIT -> [PROJECTION] -> AGGREGATE and wires A8 (`has_limit = 1`,
// `order_by_agg_idx = UINT32_MAX`) for early-stop group discovery.
bool TryExecuteLimitOverAggregate(ExecRuntimeState &state, const ExecNode &limit_node,
                                  DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (limit_node.kind != ExecNodeKind::LIMIT || !limit_node.has_limit ||
        limit_node.limit_val < 0LL || limit_node.children.size() != 1u || !limit_node.children[0]) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a8_unordered_limit") {
        return false;
    }
    std::vector<const ExecNode *> proj_chain;
    const ExecNode *agg_node = limit_node.children[0].get();
    while (agg_node != nullptr && agg_node->kind == ExecNodeKind::PROJECTION) {
        if (agg_node->children.size() != 1u || !agg_node->children[0]) {
            return false;
        }
        proj_chain.push_back(agg_node);
        agg_node = agg_node->children[0].get();
    }
    if (!agg_node || agg_node->kind != ExecNodeKind::AGGREGATE || agg_node->groups.empty() ||
        agg_node->has_extended_aggs || agg_node->has_grouping_sets ||
        agg_node->expressions.empty() ||
        agg_node->expressions.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }

    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off =
        (limit_node.has_offset && limit_node.offset_val > 0LL)
            ? static_cast<uint64_t>(limit_node.offset_val)
            : 0ULL;
    if (lim == 0ULL) {
        GroupedAggExecOptions a8_zero;
        a8_zero.has_limit = true;
        a8_zero.limit_k = 0ULL;
        a8_zero.offset_m = off;
        a8_zero.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
        RecordEmptyGroupedAggVariant(state, &a8_zero);
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings,
                                             state.device_id);
        return true;
    }

    GroupedAggExecOptions a8_opts;
    a8_opts.has_limit = true;
    a8_opts.limit_k = lim;
    a8_opts.offset_m = off;
    a8_opts.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    a8_opts.order_desc = false;

    DeviceTable stage = ExecuteAggregateNodeImpl(state, *agg_node, &a8_opts);
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
    }
    out_table = std::move(stage);
    out_table.bindings = limit_node.output_bindings;
    return true;
}

template <typename F>
inline int CompareFloatDuckDbHost(F a, F b) {
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    if (a_nan || b_nan) {
        if (a_nan && b_nan) {
            return 0;
        }
        return a_nan ? 1 : -1;
    }
    if (a < b) {
        return -1;
    }
    if (a > b) {
        return 1;
    }
    return 0;
}

inline int CompareHostFlatVectorElem(const Vector &vec, idx_t ra, idx_t rb, bool &supported) {
    switch (vec.GetType().InternalType()) {
    case PhysicalType::BOOL: {
        const bool *d = FlatVector::GetData<bool>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT8: {
        const int8_t *d = FlatVector::GetData<int8_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT16: {
        const int16_t *d = FlatVector::GetData<int16_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT32: {
        const int32_t *d = FlatVector::GetData<int32_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT64: {
        const int64_t *d = FlatVector::GetData<int64_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::INT128: {
        const hugeint_t *d = FlatVector::GetData<hugeint_t>(vec);
        if (d[ra].upper != d[rb].upper) {
            return (d[ra].upper < d[rb].upper) ? -1 : 1;
        }
        if (d[ra].lower != d[rb].lower) {
            return (d[ra].lower < d[rb].lower) ? -1 : 1;
        }
        return 0;
    }
    case PhysicalType::UINT8: {
        const uint8_t *d = FlatVector::GetData<uint8_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT16: {
        const uint16_t *d = FlatVector::GetData<uint16_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT32: {
        const uint32_t *d = FlatVector::GetData<uint32_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT64: {
        const uint64_t *d = FlatVector::GetData<uint64_t>(vec);
        return (d[ra] == d[rb]) ? 0 : (d[ra] < d[rb] ? -1 : 1);
    }
    case PhysicalType::UINT128: {
        const uhugeint_t *d = FlatVector::GetData<uhugeint_t>(vec);
        if (d[ra].upper != d[rb].upper) {
            return (d[ra].upper < d[rb].upper) ? -1 : 1;
        }
        if (d[ra].lower != d[rb].lower) {
            return (d[ra].lower < d[rb].lower) ? -1 : 1;
        }
        return 0;
    }
    case PhysicalType::FLOAT: {
        const float *d = FlatVector::GetData<float>(vec);
        return CompareFloatDuckDbHost(d[ra], d[rb]);
    }
    case PhysicalType::DOUBLE: {
        const double *d = FlatVector::GetData<double>(vec);
        return CompareFloatDuckDbHost(d[ra], d[rb]);
    }
    case PhysicalType::VARCHAR: {
        const string_t *d = FlatVector::GetData<string_t>(vec);
        const idx_t la = d[ra].GetSize();
        const idx_t lb = d[rb].GetSize();
        const idx_t lm = (la < lb) ? la : lb;
        const int cmp = (lm > 0)
                            ? std::memcmp(d[ra].GetData(), d[rb].GetData(), static_cast<size_t>(lm))
                            : 0;
        if (cmp != 0) {
            return (cmp < 0) ? -1 : 1;
        }
        if (la != lb) {
            return (la < lb) ? -1 : 1;
        }
        return 0;
    }
    default:
        supported = false;
        return 0;
    }
}

bool TryExecuteTinyHostSortOrTopN(ExecRuntimeState &state, const ExecNode &node,
                                  const DeviceTable &input, DeviceTable &out_table) {
    if (!IsHostBackedTable(input)) {
        return false;
    }
    if (state.forced_variant == "sort.v2_multi_key_gpu" ||
        state.forced_variant == "sort.v2_topn_gpu") {
        return false;
    }
    shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
    if (!in_coll || in_coll->ColumnCount() != input.bindings.size()) {
        return false;
    }

    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const uint64_t nrows = input.row_count;
    const uint64_t offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : nrows;

    if (nrows == 0ULL || (is_topn && (offset_m >= nrows || limit_k == 0ULL))) {
        shared_ptr<ColumnDataCollection> empty_coll =
            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
        out_table = MakeHostBackedTable(state, empty_coll, node.output_bindings);
        return true;
    }

    if (nrows > static_cast<uint64_t>(STANDARD_VECTOR_SIZE) || in_coll->ChunkCount() != 1u) {
        return false;
    }

    const vector<LogicalType> &in_types = in_coll->Types();
    vector<LogicalType> projected_types;
    if (node.projection_map.empty()) {
        projected_types = in_types;
    } else {
        projected_types.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            if (node.projection_map[i] >= in_types.size()) {
                return false;
            }
            projected_types.push_back(in_types[node.projection_map[i]]);
        }
    }
    if (projected_types.size() != node.output_types.size()) {
        return false;
    }
    for (size_t i = 0; i < projected_types.size(); ++i) {
        if (projected_types[i] != node.output_types[i]) {
            return false;
        }
    }

    ColumnDataScanState scan_state;
    in_coll->InitializeScan(scan_state);
    DataChunk flat_in;
    in_coll->InitializeScanChunk(flat_in);
    if (!in_coll->Scan(scan_state, flat_in) || static_cast<uint64_t>(flat_in.size()) != nrows) {
        return false;
    }
    flat_in.Flatten();

    std::vector<uint32_t> order_idx(static_cast<size_t>(nrows));
    for (uint64_t i = 0; i < nrows; ++i) {
        order_idx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    }

    if (!node.orders.empty()) {
        std::unordered_map<idx_t, idx_t> col_to_in_slot;
        std::vector<idx_t> used_input_cols;
        vector<unique_ptr<Expression>> rewritten;
        vector<LogicalType> key_types;
        rewritten.reserve(node.orders.size());
        key_types.reserve(node.orders.size());
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (!node.orders[i].expression) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
            const PhysicalType pt = node.orders[i].expression->return_type.InternalType();
            switch (pt) {
            case PhysicalType::BOOL:
            case PhysicalType::INT8:
            case PhysicalType::INT16:
            case PhysicalType::INT32:
            case PhysicalType::INT64:
            case PhysicalType::INT128:
            case PhysicalType::UINT8:
            case PhysicalType::UINT16:
            case PhysicalType::UINT32:
            case PhysicalType::UINT64:
            case PhysicalType::UINT128:
            case PhysicalType::FLOAT:
            case PhysicalType::DOUBLE:
            case PhysicalType::VARCHAR:
                break;
            default:
                return false;
            }
            unique_ptr<Expression> cp = node.orders[i].expression->Copy();
            if (!RewriteExprForHostBatchSchema(cp, input.bindings, in_types, col_to_in_slot,
                                               used_input_cols)) {
                return false;
            }
            key_types.push_back(node.orders[i].expression->return_type);
            rewritten.push_back(std::move(cp));
        }

        vector<LogicalType> used_types;
        used_types.reserve(used_input_cols.size());
        for (size_t i = 0; i < used_input_cols.size(); ++i) {
            used_types.push_back(in_types[used_input_cols[i]]);
        }
        DataChunk key_in_chunk;
        if (!used_types.empty()) {
            key_in_chunk.InitializeEmpty(used_types);
            for (size_t i = 0; i < used_input_cols.size(); ++i) {
                key_in_chunk.data[i].Reference(flat_in.data[used_input_cols[i]]);
            }
        }
        key_in_chunk.SetCardinality(static_cast<idx_t>(nrows));

        ExpressionExecutor executor(state.exec_ctx.client);
        for (size_t i = 0; i < rewritten.size(); ++i) {
            executor.AddExpression(*rewritten[i]);
        }
        DataChunk key_chunk;
        key_chunk.Initialize(Allocator::Get(state.exec_ctx.client), key_types);
        executor.Execute(key_in_chunk, key_chunk);
        key_chunk.Flatten();

        bool cmp_supported = true;
        std::stable_sort(order_idx.begin(), order_idx.end(), [&](uint32_t a, uint32_t b) -> bool {
            for (size_t k = 0; k < node.orders.size(); ++k) {
                const Vector &kv = key_chunk.data[k];
                const ValidityMask &vm = FlatVector::Validity(kv);
                const bool a_null = !vm.RowIsValid(static_cast<idx_t>(a));
                const bool b_null = !vm.RowIsValid(static_cast<idx_t>(b));
                if (a_null || b_null) {
                    if (a_null && b_null) {
                        continue;
                    }
                    const bool nulls_first =
                        (node.orders[k].null_order == OrderByNullType::NULLS_FIRST);
                    return nulls_first ? a_null : b_null;
                }
                const int c = CompareHostFlatVectorElem(kv, static_cast<idx_t>(a),
                                                        static_cast<idx_t>(b), cmp_supported);
                if (c != 0) {
                    const bool desc = (node.orders[k].type == OrderType::DESCENDING);
                    return desc ? (c > 0) : (c < 0);
                }
            }
            return false;
        });
        if (!cmp_supported) {
            return false;
        }
    }

    const uint64_t out_n = is_topn ? std::min<uint64_t>(limit_k, nrows - offset_m) : nrows;
    SelectionVector sel(static_cast<idx_t>(out_n));
    for (uint64_t i = 0; i < out_n; ++i) {
        sel.set_index(static_cast<idx_t>(i),
                      static_cast<sel_t>(order_idx[static_cast<size_t>(offset_m + i)]));
    }

    DataChunk out_chunk;
    out_chunk.InitializeEmpty(projected_types);
    if (node.projection_map.empty()) {
        for (size_t c = 0; c < projected_types.size(); ++c) {
            out_chunk.data[c].Reference(flat_in.data[c]);
        }
    } else {
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            out_chunk.data[i].Reference(flat_in.data[node.projection_map[i]]);
        }
    }
    out_chunk.SetCardinality(static_cast<idx_t>(nrows));
    out_chunk.Slice(sel, static_cast<idx_t>(out_n));
    out_chunk.Flatten();

    shared_ptr<ColumnDataCollection> out_coll =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, projected_types);
    out_coll->Append(out_chunk);
    state.stats.host_sort_rows += nrows;
    out_table = MakeHostBackedTable(state, out_coll, node.output_bindings);
    return true;
}

// M5 Routing Hook D: Zero-materialization TinyAlu Sort-Key + Bounded Top-N with multi-key
// tie-breakers and direct FIXED_COMP reads. Falls back cleanly on TENZZA_SORT_ERR_UNSUPPORTED.
bool TryExecuteTinyAluTopNOnTable(ExecRuntimeState &state, const ExecNode &node,
                                  const DeviceTable &input, DeviceTable &out_table) {
    if (state.disable_specializations || node.kind != ExecNodeKind::TOP_N ||
        !node.has_limit || node.limit_val <= 0LL || node.orders.empty() ||
        node.orders.size() > TENZZA_SORT_MAX_KEYS || input.row_count == 0ULL) {
        return false;
    }
    const bool forced_tiny_topn = (state.forced_variant == "sort.tiny_alu_topn");
    if (!state.forced_variant.empty() && !forced_tiny_topn) {
        return false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSortTinyAluTopN()) {
        return false;
    }

    const uint64_t offset_m =
        (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t limit_k = static_cast<uint64_t>(node.limit_val);
    if (offset_m >= input.row_count) {
        state.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn");
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    std::vector<idx_t> compact_src_slots;
    std::unordered_map<idx_t, uint32_t> src_to_compact;
    auto add_compact_col = [&](idx_t src_c, uint32_t &out_idx) -> bool {
        if (src_c >= input.columns.size()) {
            return false;
        }
        const DeviceColumn &col = input.columns[src_c];
        if (col.IsNativeNested() || col.IsTransientDict() || col.IsIndexedStoreRef() ||
            col.dtype > TENZZA_DTYPE_BOOL) {
            return false;
        }
        std::unordered_map<idx_t, uint32_t>::const_iterator it = src_to_compact.find(src_c);
        if (it != src_to_compact.end()) {
            out_idx = it->second;
            return true;
        }
        out_idx = static_cast<uint32_t>(compact_src_slots.size());
        src_to_compact[src_c] = out_idx;
        compact_src_slots.push_back(src_c);
        return true;
    };

    const size_t nkeys = node.orders.size();
    std::vector<TenzzaSortKeySpec> key_specs(nkeys);
    std::vector<LoweredExprProgram> lowered_progs(nkeys);
    std::vector<uint8_t> is_expr_key(nkeys, 0u);
    bool any_expr_key = false;

    for (size_t k = 0u; k < nkeys; ++k) {
        const ExecOrderSpec &ord = node.orders[k];
        if (!ord.expression || ExprContainsErrorFunction(*ord.expression)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*ord.expression);

        std::memset(&key_specs[k], 0, sizeof(TenzzaSortKeySpec));
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TENZZA_ORDER_NULLS_LAST;
        } else {
            fl |= TENZZA_ORDER_NULLS_FIRST;
        }
        key_specs[k].order_flags = fl;

        const Expression &oe = *ord.expression;
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            idx_t found_c = 0;
            if (!input.FindColumnByBinding(oe.Cast<BoundColumnRefExpression>().binding, found_c)) {
                return false;
            }
            uint32_t cidx = 0u;
            if (!add_compact_col(found_c, cidx)) {
                return false;
            }
            key_specs[k].col_idx = cidx;
        } else if (oe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t found_c = oe.Cast<BoundReferenceExpression>().index;
            uint32_t cidx = 0u;
            if (!add_compact_col(found_c, cidx)) {
                return false;
            }
            key_specs[k].col_idx = cidx;
        } else {
            ExprLoweringOptions lopts;
            lopts.site = ExprLoweringSite::PROJECTION;
            LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(oe, lopts);
            if (!lowered.ok || lowered.uses_int128 || lowered.produces_varchar ||
                !lowered.string_ops.empty() || lowered.program.collation_is_non_binary != 0u ||
                lowered.program.num_instructions == 0u ||
                lowered.program.num_instructions > 48u ||
                lowered.program.max_live_regs > 8u || lowered.program.output_reg >= 8u ||
                lowered.program.output_dtype > TENZZA_DTYPE_BOOL ||
                lowered.inputs.size() > 8u) {
                return false;
            }
            std::vector<uint8_t> remap(lowered.inputs.size(), 0u);
            for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
                idx_t src_c = 0;
                if (lowered.inputs[i].is_bound_ref) {
                    src_c = lowered.inputs[i].ref_index;
                } else if (!input.FindColumnByBinding(lowered.inputs[i].binding, src_c)) {
                    return false;
                }
                uint32_t cidx = 0u;
                if (!add_compact_col(src_c, cidx)) {
                    return false;
                }
                remap[i] = static_cast<uint8_t>(cidx);
            }
            for (uint16_t pc = 0u; pc < lowered.program.num_instructions; ++pc) {
                TenzzaExprInstr &ins = lowered.program.instructions[pc];
                if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) {
                    return false;
                }
                if (ins.opcode == TENZZA_EOP_COLUMN) {
                    if (ins.src0_reg >= remap.size()) {
                        return false;
                    }
                    ins.src0_reg = remap[ins.src0_reg];
                }
            }
            lowered_progs[k] = std::move(lowered);
            is_expr_key[k] = 1u;
            any_expr_key = true;
            key_specs[k].col_idx = 0u;
        }
    }

    if (compact_src_slots.empty() || compact_src_slots.size() > 16u) {
        return false;
    }

    std::vector<TenzzaColumnView> compact_views;
    compact_views.reserve(compact_src_slots.size());
    for (size_t i = 0u; i < compact_src_slots.size(); ++i) {
        compact_views.push_back(input.columns[compact_src_slots[i]].MakeView());
    }

    std::vector<const TenzzaExprProgramDesc *> prog_ptrs(nkeys, nullptr);
    for (size_t k = 0u; k < nkeys; ++k) {
        if (is_expr_key[k] != 0u) {
            lowered_progs[k].program.num_inputs = static_cast<uint8_t>(compact_views.size());
            prog_ptrs[k] = &lowered_progs[k].program;
        }
    }

    TenzzaTableDesc compact_desc;
    std::memset(&compact_desc, 0, sizeof(compact_desc));
    compact_desc.num_cols = static_cast<uint32_t>(compact_views.size());
    compact_desc.row_count = input.row_count;
    compact_desc.cols = &compact_views[0];

    const uint64_t out_cap = std::min<uint64_t>(limit_k, input.row_count - offset_m);
    TenzzaSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(nkeys);
    plan.stable_tiebreak = 1u;
    plan.has_limit = 1u;
    plan.limit_k = out_cap;
    plan.offset_m = offset_m;
    plan.keys = &key_specs[0];

    DeviceBuffer d_out_ids(std::max<uint64_t>(1ULL, out_cap) * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    const uint64_t *d_filter =
        input.has_filter_bitmask ? input.filter_bitmask.As<uint64_t>() : nullptr;

    const int32_t rc = TryDispatchSortTinyAluTopN(
        compact_desc, plan, any_expr_key ? &prog_ptrs[0] : nullptr, d_filter,
        d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
        return false;
    }
    ThrowOnSortStatus(rc);

    state.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn");
    state.RecordKernelLaunch(1ULL);

    if (out_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    DeviceTable sorted;
    sorted.row_count = out_count;
    sorted.device_id = state.device_id;
    sorted.bindings = node.output_bindings;
    if (node.projection_map.empty()) {
        sorted.columns.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            sorted.columns.push_back(GatherColumn(input.columns[c], d_out_ids.As<int32_t>(),
                                                  out_count, false, state.device_id));
        }
    } else {
        sorted.columns.reserve(node.projection_map.size());
        for (size_t i = 0u; i < node.projection_map.size(); ++i) {
            const idx_t src_c = node.projection_map[i];
            sorted.columns.push_back(GatherColumn(input.columns[src_c], d_out_ids.As<int32_t>(),
                                                  out_count, false, state.device_id));
        }
    }
    out_table = std::move(sorted);
    return true;
}


// ============================================================================
// Runtime Breaker AQE (Checklist B2.3) + Scan -> Filter -> Distinct Helpers
// ============================================================================

uint64_t ObserveEffectiveRows(ExecRuntimeState &state, const DeviceTable &input) {
    if (!input.has_filter_bitmask) {
        return input.row_count;
    }
    if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) {
        return input.filter_surviving_count;
    }
    if (input.row_count >= 65536ULL && !input.filter_bitmask.Empty()) {
        uint64_t cnt = 0ULL;
        if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, cnt)) {
            return std::min<uint64_t>(cnt, input.row_count);
        }
    }
    return input.row_count;
}

// Runtime AQE: choose single-pass GPU Top-K vs direct full GPU sort using observed `eff_rows`
// and live hardware profile (NEVER stale `node.estimated_cardinality`!).
bool ShouldUseTopKModeAqe(ExecRuntimeState &state, const ExecNode &node, uint64_t eff_rows,
                          uint64_t limit_k, uint64_t offset_m) {
    if (node.kind != ExecNodeKind::TOP_N) {
        return false;
    }
    if (state.forced_variant == "sort.v2_multi_key_gpu") {
        return false;
    }
    if (state.forced_variant == "sort.v2_topn_gpu") {
        return true;
    }
    if (state.disable_specializations) {
        return true;
    }
    if (eff_rows <= 4096ULL) {
        return false;
    }
    const uint64_t target_k =
        (offset_m <= std::numeric_limits<uint64_t>::max() - limit_k)
            ? (offset_m + limit_k)
            : std::numeric_limits<uint64_t>::max();
    if (target_k == 0ULL || target_k >= eff_rows) {
        return false;
    }
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    (void)hw;
    const uint64_t topk_cap = std::min<uint64_t>(65536ULL, eff_rows / 4ULL);
    return target_k <= topk_cap;
}

// Runtime AQE: choose single-pass A4 Hash Distinct vs L2-Radix / A5 Partitioned Distinct based on
// actual observed `eff_rows`, key widths, and live GPU VRAM budget (`QueryGpuHardwareCostProfile`).
int32_t SelectDistinctVariantAqe(ExecRuntimeState &state, const DeviceTable &key_table,
                                 uint64_t eff_rows) {
    int32_t forced_hint = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) {
        if (TryParseForcedAggVariant(state.forced_variant, forced_hint)) {
            return forced_hint;
        }
        return TENZZA_AGG_VARIANT_AUTO;
    }
    if (state.disable_specializations) {
        return TENZZA_AGG_VARIANT_AUTO;
    }

    const size_t nkeys = key_table.columns.size();
    bool any_varchar = false;
    uint64_t bytes_per_row = 24ULL;
    for (size_t c = 0u; c < nkeys; ++c) {
        const DeviceColumn &col = key_table.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            any_varchar = true;
            uint64_t avg_len = 64ULL;
            if (col.IsFlat() && col.row_count > 0ULL && col.byte_count > 0ULL) {
                avg_len = std::max<uint64_t>(16ULL, col.byte_count / col.row_count);
            }
            bytes_per_row += avg_len + 16ULL;
        } else if (col.dtype == TENZZA_DTYPE_I128) {
            bytes_per_row += 16ULL;
        } else {
            bytes_per_row += 8ULL;
        }
    }

    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    const uint64_t total_vram =
        (hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (4ULL << 30);
    const uint64_t vram_hash_budget = std::max<uint64_t>(256ULL << 20, total_vram / 4ULL);
    const uint64_t est_hash_bytes =
        (eff_rows <= std::numeric_limits<uint64_t>::max() / (bytes_per_row * 2ULL))
            ? (eff_rows * bytes_per_row * 2ULL)
            : std::numeric_limits<uint64_t>::max();

    if (!any_varchar && eff_rows <= 16000000ULL && est_hash_bytes <= vram_hash_budget) {
        // AUTO selects single-pass E5/A4 Hash Distinct without blocking E5 JIT fusion.
        return TENZZA_AGG_VARIANT_AUTO;
    }
    if (est_hash_bytes > vram_hash_budget || (any_varchar && eff_rows > 16000000ULL)) {
        if (!any_varchar && nkeys <= 4u) {
            return TENZZA_AGG_VARIANT_L2_RADIX;
        }
        return TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    }
    return TENZZA_AGG_VARIANT_AUTO;
}

bool IsDistinctAggEligibleType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id != LogicalTypeId::INTERVAL && id != LogicalTypeId::LIST &&
           id != LogicalTypeId::STRUCT && id != LogicalTypeId::MAP &&
           id != LogicalTypeId::ARRAY;
}

bool IsNodeCteCachedSort(const ExecRuntimeState &state, const ExecNode &node) {
    return state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(node) != nullptr;
}

// Attempts to lower plain `DISTINCT` (where distinct keys bijectively cover all output columns)
// into a 0-agg `ExecNodeKind::AGGREGATE` dispatched via `TryExecuteFusedExprAggregate` (with
// `ExecuteAggregateNodeImpl` fallback), unlocking whole-stage E5 Scan->Filter->Expr->Distinct,
// ZoneMap pruning, Mode F0 bitmask straight into Distinct, 1..8 keys, and Dict-Lifting!
bool TryExecutePlainDistinctAsFusedAgg(ExecRuntimeState &state, const ExecNode &node,
                                       DeviceTable &out_table) {
    if (state.disable_specializations || node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    int32_t forced_agg = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty() && !TryParseForcedAggVariant(state.forced_variant, forced_agg)) {
        return false;
    }

    const ExecNode &child = *node.children[0];
    const size_t num_out = node.output_bindings.size();
    if (num_out == 0u || num_out > TENZZA_AGG_MAX_KEYS ||
        node.output_types.size() != num_out || child.output_bindings.size() != num_out ||
        child.output_types.size() != num_out) {
        return false;
    }
    for (size_t c = 0u; c < num_out; ++c) {
        if (!IsDistinctAggEligibleType(node.output_types[c]) ||
            node.output_types[c] != child.output_types[c]) {
            return false;
        }
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
    }

    // Verify plain DISTINCT: either `expressions.empty()` (all output cols are keys) OR
    // `expressions` bijectively covers all `0 .. num_out - 1` output columns of `child`.
    if (!node.expressions.empty()) {
        if (node.expressions.size() != num_out) {
            return false;
        }
        std::vector<uint8_t> covered(num_out, 0u);
        size_t covered_cnt = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) {
                return false;
            }
            const Expression &e = *node.expressions[i];
            CheckNonBinaryCollationOrThrow(e);
            size_t slot = num_out;
            if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) {
                    return false;
                }
                for (size_t c = 0u; c < num_out; ++c) {
                    if (child.output_bindings[c] == cr.binding) {
                        slot = c;
                        break;
                    }
                }
            } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = e.Cast<BoundReferenceExpression>().index;
                if (idx < num_out) {
                    slot = static_cast<size_t>(idx);
                }
            } else {
                return false;
            }
            if (slot >= num_out || covered[slot] != 0u ||
                e.return_type != child.output_types[slot]) {
                return false;
            }
            covered[slot] = 1u;
            ++covered_cnt;
        }
        if (covered_cnt != num_out) {
            return false;
        }
    }

    ExecNode agg_node;
    agg_node.kind = ExecNodeKind::AGGREGATE;
    agg_node.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg_node.children.push_back(node.children[0]);
    agg_node.output_bindings = node.output_bindings;
    agg_node.output_types = node.output_types;
    agg_node.has_estimated_cardinality = node.has_estimated_cardinality;
    agg_node.estimated_cardinality = node.estimated_cardinality;
    agg_node.opt_fusion_boundary = node.opt_fusion_boundary;
    agg_node.opt_dict_output_mask = node.opt_dict_output_mask;
    agg_node.groups.reserve(num_out);
    for (size_t c = 0u; c < num_out; ++c) {
        agg_node.groups.push_back(
            make_uniq<BoundColumnRefExpression>(child.output_types[c], child.output_bindings[c]));
    }

    DeviceTable fused_out;
    if (TryExecuteFusedExprAggregate(state, agg_node, nullptr, nullptr, fused_out)) {
        fused_out.bindings = node.output_bindings;
        out_table = std::move(fused_out);
        return true;
    }

    DeviceTable agg_out = ExecuteAggregateNodeImpl(state, agg_node, nullptr);
    agg_out.bindings = node.output_bindings;
    out_table = std::move(agg_out);
    return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130

static const size_t kMaxDistinctOnProjDepth = 4u;
static const size_t kMaxDistinctOnInlinedNodes = 256u;

void MarkUncondDistinctProjRefs(
    const Expression &expr,
    const std::unordered_map<uint64_t, size_t> &layer_bmap,
    std::vector<uint8_t> &strict_used_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                layer_bmap.find(PackBindingKey(cr.binding));
            if (it != layer_bmap.end() && it->second < strict_used_out.size()) {
                strict_used_out[it->second] = 1u;
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < strict_used_out.size()) {
            strict_used_out[static_cast<size_t>(idx)] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION) {
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR &&
        expr.Cast<BoundOperatorExpression>().GetExpressionType() ==
            ExpressionType::OPERATOR_COALESCE) {
        return;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION &&
        StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name) == "nullif") {
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        MarkUncondDistinctProjRefs(child, layer_bmap, strict_used_out);
    });
}

bool InlineSingleDistinctProjLayer(
    unique_ptr<Expression> &expr_ptr, const ExecNode &proj_node,
    const std::unordered_map<uint64_t, size_t> &proj_bmap, size_t &budget) {
    if (!expr_ptr || budget == 0u) {
        return false;
    }
    --budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            proj_bmap.find(PackBindingKey(cr.binding));
        if (it == proj_bmap.end() || it->second >= proj_node.expressions.size() ||
            !proj_node.expressions[it->second]) {
            return false;
        }
        expr_ptr = proj_node.expressions[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= proj_node.expressions.size() || !proj_node.expressions[idx]) {
            return false;
        }
        expr_ptr = proj_node.expressions[idx]->Copy();
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSingleDistinctProjLayer(child, proj_node, proj_bmap, budget)) {
            ok = false;
        }
    });
    return ok;
}

bool NormalizeDistinctBaseBoundRefs(unique_ptr<Expression> &expr_ptr,
                                    const std::vector<StoreColSpec> &base_specs,
                                    const vector<ColumnBinding> &base_bindings) {
    if (!expr_ptr) {
        return false;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= base_specs.size() || idx >= base_bindings.size()) {
            return false;
        }
        expr_ptr = make_uniq<BoundColumnRefExpression>(
            base_specs[static_cast<size_t>(idx)].logical_type,
            base_bindings[static_cast<size_t>(idx)]);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !NormalizeDistinctBaseBoundRefs(child, base_specs, base_bindings)) {
            ok = false;
        }
    });
    return ok;
}

// Late-materialization `DISTINCT ON` over `[PROJ*] -> [FILTER] -> SEQ_SCAN`:
// runs grouped agg / E5 on ONLY the distinct key columns requesting `d_rep_row_ids_out`
// (`materialize_keys = false`), then decodes/materializes remaining wide payload columns ONLY
// for the `G` distinct representative row IDs!
bool TryExecuteDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node,
                                       DeviceTable &out_table) {
    if (state.disable_specializations || node.expressions.empty() ||
        node.expressions.size() > TENZZA_AGG_MAX_KEYS || node.children.size() != 1u ||
        !node.children[0]) {
        return false;
    }
    int32_t forced_agg = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty() && !TryParseForcedAggVariant(state.forced_variant, forced_agg)) {
        return false;
    }

    std::vector<const ExecNode *> mid_projs;
    const ExecNode *mid_filter = nullptr;
    const ExecNode *cur_child = node.children[0].get();
    while (cur_child != nullptr && cur_child->kind == ExecNodeKind::PROJECTION &&
           mid_projs.size() < kMaxDistinctOnProjDepth) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            cur_child->expressions.size() != cur_child->output_bindings.size() ||
            IsNodeCteCachedSort(state, *cur_child)) {
            return false;
        }
        mid_projs.push_back(cur_child);
        cur_child = cur_child->children[0].get();
    }
    if (cur_child != nullptr && cur_child->kind == ExecNodeKind::FILTER) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            IsNodeCteCachedSort(state, *cur_child)) {
            return false;
        }
        mid_filter = cur_child;
        cur_child = cur_child->children[0].get();
    }
    const ExecNode *scan_node = cur_child;
    if (!scan_node || scan_node->kind != ExecNodeKind::SEQ_SCAN ||
        IsNodeCteCachedSort(state, *scan_node)) {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    std::vector<StoreColSpec> base_specs;
    const vector<ColumnBinding> *base_binds_ptr =
        mid_filter ? &mid_filter->output_bindings : &scan_node->output_bindings;
    if (mid_filter && !mid_filter->projection_map.empty()) {
        base_specs.reserve(mid_filter->projection_map.size());
        for (size_t i = 0u; i < mid_filter->projection_map.size(); ++i) {
            const idx_t idx = mid_filter->projection_map[i];
            if (idx >= scan_out_specs.size()) {
                return false;
            }
            base_specs.push_back(scan_out_specs[idx]);
        }
    } else {
        base_specs = scan_out_specs;
    }
    if (base_specs.size() != base_binds_ptr->size()) {
        return false;
    }
    const vector<ColumnBinding> base_bindings = *base_binds_ptr;

    std::vector<std::unordered_map<uint64_t, size_t>> mid_bmaps(mid_projs.size());
    std::vector<std::vector<uint8_t>> mid_strict_key(mid_projs.size());
    for (size_t p = 0u; p < mid_projs.size(); ++p) {
        const ExecNode *mp = mid_projs[p];
        mid_bmaps[p].reserve(mp->output_bindings.size());
        for (size_t i = 0u; i < mp->output_bindings.size(); ++i) {
            mid_bmaps[p][PackBindingKey(mp->output_bindings[i])] = i;
        }
        mid_strict_key[p].assign(mp->expressions.size(), 0u);
    }
    if (!mid_projs.empty()) {
        for (size_t k = 0u; k < node.expressions.size(); ++k) {
            if (!node.expressions[k]) return false;
            MarkUncondDistinctProjRefs(*node.expressions[k], mid_bmaps[0], mid_strict_key[0]);
        }
        for (size_t p = 0u; p + 1u < mid_projs.size(); ++p) {
            for (size_t i = 0u; i < mid_projs[p]->expressions.size(); ++i) {
                if (mid_strict_key[p][i] != 0u && mid_projs[p]->expressions[i]) {
                    MarkUncondDistinctProjRefs(*mid_projs[p]->expressions[i], mid_bmaps[p + 1u],
                                               mid_strict_key[p + 1u]);
                }
            }
        }
        for (size_t p = 0u; p < mid_projs.size(); ++p) {
            for (size_t i = 0u; i < mid_projs[p]->expressions.size(); ++i) {
                if (!mid_projs[p]->expressions[i]) return false;
                const Expression &pe = *mid_projs[p]->expressions[i];
                CheckNonBinaryCollationOrThrow(pe);
                if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe)) {
                    return false;
                }
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe) && mid_strict_key[p][i] == 0u) {
                    return false;
                }
            }
        }
    }

    std::unordered_map<uint64_t, size_t> base_bind_to_slot;
    base_bind_to_slot.reserve(base_bindings.size());
    for (size_t i = 0u; i < base_bindings.size(); ++i) {
        base_bind_to_slot[PackBindingKey(base_bindings[i])] = i;
    }

    vector<unique_ptr<Expression>> inlined_keys;
    inlined_keys.reserve(node.expressions.size());
    std::unordered_set<uint64_t> key_binds;
    std::unordered_set<idx_t> key_refs;
    bool bad_ref = false;
    bool any_expr_key = false;
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        if (!node.expressions[k]) return false;
        unique_ptr<Expression> cp = node.expressions[k]->Copy();
        size_t budget = kMaxDistinctOnInlinedNodes;
        for (size_t p = 0u; p < mid_projs.size(); ++p) {
            if (!InlineSingleDistinctProjLayer(cp, *mid_projs[p], mid_bmaps[p], budget)) {
                return false;
            }
        }
        if (!NormalizeDistinctBaseBoundRefs(cp, base_specs, base_bindings) || cp->IsVolatile() ||
            cp->HasSubquery() || ExprContainsErrorFunction(*cp) ||
            !IsDistinctAggEligibleType(cp->return_type)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*cp);
        if (!CollectExprRefsRecursive(*cp, key_binds, key_refs, bad_ref) || bad_ref ||
            !key_refs.empty()) {
            return false;
        }
        if (cp->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            any_expr_key = true;
        } else {
            const BoundColumnRefExpression &cr = cp->Cast<BoundColumnRefExpression>();
            std::unordered_map<uint64_t, size_t>::const_iterator bit =
                base_bind_to_slot.find(PackBindingKey(cr.binding));
            if (bit == base_bind_to_slot.end() ||
                base_specs[bit->second].logical_type != cp->return_type) {
                any_expr_key = true;
            }
        }
        inlined_keys.push_back(std::move(cp));
    }

    std::vector<StoreColSpec> key_col_specs;
    vector<ColumnBinding> key_col_bindings;
    key_col_specs.reserve(key_binds.size());
    key_col_bindings.reserve(key_binds.size());
    for (std::unordered_set<uint64_t>::const_iterator it = key_binds.begin();
         it != key_binds.end(); ++it) {
        std::unordered_map<uint64_t, size_t>::const_iterator bit = base_bind_to_slot.find(*it);
        if (bit == base_bind_to_slot.end()) {
            return false;
        }
        key_col_specs.push_back(base_specs[bit->second]);
        key_col_bindings.push_back(base_bindings[bit->second]);
    }
    if (key_col_specs.size() >= base_specs.size() && mid_projs.empty()) {
        return false;
    }

    if (src.total_rows == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    DeviceBuffer direct_bitmask;
    const bool has_any_filter =
        (scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty() ||
        (mid_filter != nullptr && !mid_filter->expressions.empty());
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, *scan_node, mid_filter, scan_out_specs, resident_refs, has_sel, d_surv_ids,
            surviving, &pred_col, has_any_filter, true, false, &direct_bitmask)) {
        return false;
    }

    DeviceBuffer d_filter_bits;
    bool use_lazy_filter_mask = false;
    uint64_t eff_rows = surviving;
    if (has_sel) {
        if (!direct_bitmask.Empty()) {
            d_filter_bits = std::move(direct_bitmask);
            use_lazy_filter_mask = true;
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL &&
                   d_surv_ids.Empty()) {
            d_filter_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
            use_lazy_filter_mask = true;
        }
        if (use_lazy_filter_mask) {
            uint64_t pop_surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, d_filter_bits, src.total_rows, pop_surv)) {
                eff_rows = pop_surv;
                if (pop_surv == 0ULL) {
                    out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    return true;
                }
            } else {
                eff_rows = src.total_rows;
            }
        } else if (surviving == 0ULL) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
    }

    auto materialize_key_base = [&](bool compact_now, DeviceTable &key_base_out) -> bool {
        std::vector<DeviceColumn> kcols;
        if (compact_now && use_lazy_filter_mask) {
            d_surv_ids.Allocate(std::max<uint64_t>(1ULL, eff_rows) * sizeof(uint32_t),
                                state.device_id);
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.select_nonzero(nullptr, d_filter_bits.As<uint64_t>(),
                                                src.total_rows, d_surv_ids.As<uint32_t>(),
                                                &surviving, state.device_id),
                            "TryExecuteDistinctOnOverStoreScan:compact_mask");
            state.RecordKernelLaunch(1ULL);
            use_lazy_filter_mask = false;
            eff_rows = surviving;
            if (surviving == 0ULL) {
                return true;
            }
        }
        const bool use_rids = has_sel && !use_lazy_filter_mask;
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, key_col_specs, use_rids ? d_surv_ids.As<int32_t>() : nullptr,
                use_rids ? surviving : src.total_rows, resident_refs, kcols,
                use_rids ? &d_surv_ids : nullptr)) {
            return false;
        }
        key_base_out = DeviceTable();
        key_base_out.row_count = use_rids ? surviving : src.total_rows;
        key_base_out.device_id = state.device_id;
        key_base_out.bindings = key_col_bindings;
        key_base_out.columns = std::move(kcols);
        if (use_lazy_filter_mask) {
            key_base_out.has_filter_bitmask = true;
            key_base_out.filter_bitmask = d_filter_bits.Share();
            key_base_out.has_filter_surviving_count = (eff_rows <= src.total_rows);
            key_base_out.filter_surviving_count = eff_rows;
        }
        return true;
    };

    DeviceTable key_base;
    if (!materialize_key_base(false, key_base)) {
        return false;
    }

    // Prepare 1 synthetic COUNT_STAR agg spec + request `d_rep_row_ids` (`materialize_keys=false`)!
    std::vector<TenzzaAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> agg_types(1, LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes(1, TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps(1, 0ULL);

    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    std::memset(&res_desc, 0, sizeof(res_desc));
    bool ran_fused_agg = false;

    // Fast Path: when any key is an eligible inline E3 expression, pass inline key programs
    // straight into `tenzza_agg_eval_fused` with `d_rep_row_ids_out` (zero intermediate key mat!).
    if (any_expr_key && GetNativeAnalyticalApi().HasGroupedAggFused() &&
        key_base.columns.size() <= 255u) {
        const size_t nkeys = inlined_keys.size();
        std::vector<TenzzaAggKeySpec> fkspecs(nkeys);
        std::vector<LoweredExprProgram> kprogs(nkeys);
        std::vector<uint8_t> is_ek(nkeys, 0u);
        std::vector<LogicalType> fkey_types;
        std::vector<TenzzaDType> fkey_dtypes;
        fkey_types.reserve(nkeys);
        fkey_dtypes.reserve(nkeys);
        std::vector<std::vector<TenzzaColumnView>> per_key_views(nkeys);
        bool lower_ok = true;

        for (size_t k = 0u; k < nkeys && lower_ok; ++k) {
            std::memset(&fkspecs[k], 0, sizeof(TenzzaAggKeySpec));
            fkey_types.push_back(inlined_keys[k]->return_type);
            TenzzaDType kdt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(inlined_keys[k]->return_type, kdt)) {
                lower_ok = false;
                break;
            }
            fkey_dtypes.push_back(kdt);

            idx_t dslot = 0;
            if (inlined_keys[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                key_base.FindColumnByBinding(
                    inlined_keys[k]->Cast<BoundColumnRefExpression>().binding, dslot) &&
                dslot < key_base.columns.size() &&
                key_base.columns[dslot].logical_type == inlined_keys[k]->return_type) {
                fkspecs[k].col_idx = static_cast<uint32_t>(dslot);
            } else {
                ExprLoweringOptions lopts;
                lopts.site = ExprLoweringSite::GROUP_BY_KEY;
                LoweredExprProgram lp =
                    ExprProgramLowerer::LowerExpression(*inlined_keys[k], lopts);
                if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() ||
                    lp.program.collation_is_non_binary != 0u ||
                    lp.program.output_dtype == TENZZA_DTYPE_I128 ||
                    lp.program.output_dtype == TENZZA_DTYPE_VARCHAR ||
                    lp.program.num_instructions == 0u ||
                    lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
                    lower_ok = false;
                    break;
                }
                per_key_views[k].reserve(lp.inputs.size());
                for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                    idx_t cslot = 0;
                    if (lp.inputs[i].is_bound_ref) {
                        if (lp.inputs[i].ref_index >= key_base.columns.size()) {
                            lower_ok = false;
                            break;
                        }
                        cslot = lp.inputs[i].ref_index;
                    } else if (!key_base.FindColumnByBinding(lp.inputs[i].binding, cslot)) {
                        lower_ok = false;
                        break;
                    }
                    DeviceColumn &ic = key_base.columns[cslot];
                    if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR ||
                        ic.IsNativeNested()) {
                        lower_ok = false;
                        break;
                    }
                    if (ic.IsTransientDict() || ic.IsIndexedStoreRef()) {
                        EnsureFlatOnGpu(ic, state.device_id);
                    }
                    per_key_views[k].push_back(ic.MakeView());
                }
                if (lower_ok) {
                    lp.program.num_inputs = static_cast<uint8_t>(per_key_views[k].size());
                    kprogs[k] = std::move(lp);
                    is_ek[k] = 1u;
                    fkspecs[k].is_expr = 1u;
                    fkspecs[k].col_idx = 0u;
                }
            }
        }
        if (lower_ok) {
            std::vector<const TenzzaExprProgramDesc *> kprog_ptrs(nkeys, nullptr);
            std::vector<const TenzzaColumnView *> kview_ptrs(nkeys, nullptr);
            std::vector<uint32_t> kview_cnts(nkeys, 0u);
            for (size_t k = 0u; k < nkeys; ++k) {
                if (is_ek[k] != 0u) {
                    kprog_ptrs[k] = &kprogs[k].program;
                    kview_ptrs[k] = per_key_views[k].empty() ? nullptr : &per_key_views[k][0];
                    kview_cnts[k] = static_cast<uint32_t>(per_key_views[k].size());
                }
            }
            TenzzaAggFusedExprInput fused_in;
            std::memset(&fused_in, 0, sizeof(fused_in));
            fused_in.key_progs_or_null = &kprog_ptrs[0];
            fused_in.key_prog_cols_or_null = &kview_ptrs[0];
            fused_in.key_prog_num_cols_or_null = &kview_cnts[0];

            const int32_t aqe_v = SelectDistinctVariantAqe(state, key_base, eff_rows);
            bool unsup = false;
            try {
                RunGroupedAggWithRetry(state, key_base, fkspecs, agg_specs, agg_types, agg_dtypes,
                                       agg_vcaps, aqe_v, false, nullptr, d_rep_row_ids,
                                       out_key_cols, out_agg_cols, res_desc, &fused_in,
                                       &fkey_types, &fkey_dtypes, &unsup);
                if (!unsup) {
                    ran_fused_agg = true;
                }
            } catch (const OutOfRangeException &) {
                if (!use_lazy_filter_mask) {
                    throw;
                }
            }
        }
    }

    if (!ran_fused_agg) {
        DeviceTable key_table;
        std::vector<TenzzaAggKeySpec> key_specs;
        for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
            try {
                key_table = DeviceTable();
                key_table.row_count = key_base.row_count;
                key_table.device_id = state.device_id;
                ShareFilterBitmaskMeta(key_base, key_table);
                key_specs.clear();
                key_specs.reserve(inlined_keys.size());
                for (size_t k = 0u; k < inlined_keys.size(); ++k) {
                    DeviceColumn kc = EvaluateExprOnGpu(state, key_base, *inlined_keys[k],
                                                        ExprLoweringSite::GROUP_BY_KEY);
                    TenzzaAggKeySpec ks;
                    std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                    key_table.columns.push_back(std::move(kc));
                    key_specs.push_back(ks);
                }
                break;
            } catch (const OutOfRangeException &) {
                if (eval_pass == 0 && use_lazy_filter_mask) {
                    if (!materialize_key_base(true, key_base)) return false;
                    if (surviving == 0ULL) {
                        out_table = MakeEmptyTableFromSchema(
                            node.output_types, node.output_bindings, state.device_id);
                        return true;
                    }
                    continue;
                }
                throw;
            } catch (const ConversionException &) {
                if (eval_pass == 0 && use_lazy_filter_mask) {
                    if (!materialize_key_base(true, key_base)) return false;
                    if (surviving == 0ULL) {
                        out_table = MakeEmptyTableFromSchema(
                            node.output_types, node.output_bindings, state.device_id);
                        return true;
                    }
                    continue;
                }
                throw;
            }
        }

        const int32_t aqe_v = SelectDistinctVariantAqe(state, key_table, eff_rows);
        bool unsup = false;
        RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                               agg_vcaps, aqe_v, false, nullptr, d_rep_row_ids, out_key_cols,
                               out_agg_cols, res_desc, nullptr, nullptr, nullptr,
                               (aqe_v != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty())
                                   ? &unsup
                                   : nullptr);
        if (unsup) {
            RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                                   agg_vcaps, TENZZA_AGG_VARIANT_AUTO, false, nullptr,
                                   d_rep_row_ids, out_key_cols, out_agg_cols, res_desc);
        }
    }

    const uint64_t out_groups = res_desc.out_num_groups;
    if (out_groups == 0ULL) {
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        return true;
    }

    // Map `d_rep_row_ids` back to base scan row IDs if a compacted `d_surv_ids` was used.
    DeviceBuffer d_base_rids;
    const int32_t *base_rid_ptr = d_rep_row_ids.As<int32_t>();
    const DeviceBuffer *base_rid_buf = &d_rep_row_ids;
    if (has_sel && !use_lazy_filter_mask) {
        d_base_rids.Allocate(out_groups * sizeof(uint32_t), state.device_id);
        TenzzaColumnView surv_v;
        std::memset(&surv_v, 0, sizeof(surv_v));
        surv_v.d_data = d_surv_ids.Data();
        surv_v.row_count = surviving;
        surv_v.dtype = TENZZA_DTYPE_U32;
        surv_v.storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaColumnView map_v;
        std::memset(&map_v, 0, sizeof(map_v));
        map_v.d_data = d_base_rids.Data();
        map_v.row_count = out_groups;
        map_v.dtype = TENZZA_DTYPE_U32;
        map_v.storage_kind = TENZZA_STORAGE_FLAT;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.gather(&surv_v, d_rep_row_ids.As<int32_t>(), out_groups, 0u, &map_v,
                                    state.device_id),
                        "TryExecuteDistinctOnOverStoreScan:map_rep_rids");
        state.RecordKernelLaunch(1ULL);
        base_rid_ptr = d_base_rids.As<int32_t>();
        base_rid_buf = &d_base_rids;
    }

    // Late-materialize ALL wide payload columns ONLY for the `G = out_groups` representative rows!
    if (mid_projs.empty()) {
        if (TryMaterializeTinyTzdbRowsToHostTable(
                state, src, base_specs, node.output_types, node.output_bindings, base_rid_ptr,
                out_groups, "TryExecuteDistinctOnOverStoreScan:host_direct_d2h", out_table)) {
            return true;
        }
    }
    std::vector<DeviceColumn> final_base_cols;
    if (!MaterializeSelectedStoreColsOnGpu(state, src, base_specs, base_rid_ptr, out_groups,
                                           resident_refs, final_base_cols, base_rid_buf)) {
        return false;
    }
    DeviceTable stage;
    stage.row_count = out_groups;
    stage.device_id = state.device_id;
    stage.bindings = base_bindings;
    stage.columns = std::move(final_base_cols);
    for (size_t p = mid_projs.size(); p > 0u; --p) {
        stage = ExecuteProjectionNodeWithInput(state, *mid_projs[p - 1u], std::move(stage));
    }
    stage.bindings = node.output_bindings;
    out_table = std::move(stage);
    return true;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace

namespace ops_detail {

// Defined in ops_common.cpp (M5 Routing Hook E).
bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col);

// Defined in ops_distinct_on_r3.cpp (R3-Fix-C single-pass ordered DISTINCT ON).
#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteOrderedDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node,
                                              DeviceTable &out_table);
#endif
bool TryExecuteOrderedDistinctOnAsArgMinMax(ExecRuntimeState &state, const ExecNode &node,
                                            DeviceTable &input, DeviceTable &out_table);

DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input) {
    if (IsHostBackedTable(input)) {
        DeviceTable host_sorted;
        if (TryExecuteTinyHostSortOrTopN(state, node, input, host_sorted)) {
            return host_sorted;
        }
        EnsureHostTableUploadedToGpu(state, input);
    }

    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const uint64_t obs_eff_rows = ObserveEffectiveRows(state, input);
    const uint64_t aqe_offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t aqe_limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : obs_eff_rows;
    const bool use_topn_mode =
        ShouldUseTopKModeAqe(state, node, obs_eff_rows, aqe_limit_k, aqe_offset_m);

    // M5 Routing Hook D: try TinyAlu Top-N FIRST when Top-K AQE selects Top-K (or forced),
    // falling back seamlessly on TENZZA_SORT_ERR_UNSUPPORTED.
    if (use_topn_mode || state.forced_variant == "sort.tiny_alu_topn") {
        DeviceTable tiny_sorted;
        if (TryExecuteTinyAluTopNOnTable(state, node, input, tiny_sorted)) {
            return tiny_sorted;
        }
    }

    // F12: Filter + inline E3 expression sort key + Top-N / Order-By fast path.
    if (!state.disable_specializations) {
        DeviceTable expr_sorted;
        if (TryExecuteFusedExprSortOnTable(state, node, input, expr_sorted)) {
            return expr_sorted;
        }
    }

    auto record_empty_sort_variant = [&]() {
        if (!state.forced_variant.empty()) {
            if (state.forced_variant == "sort.v2_topn_gpu" && is_topn) {
                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            } else if (state.forced_variant == "sort.v2_multi_key_gpu") {
                state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
            }
            return;
        }
        if (use_topn_mode) {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        } else {
            state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
        }
    };

    // Zero-copy filtered SortV2 / TopN fast path: pass lazy filter_bitmask directly into
    // `tenzza_sort_multi_key_filtered` without compacting millions of filtered rows!
    if (input.has_filter_bitmask && input.row_count > 0ULL && !node.orders.empty() &&
        node.orders.size() <= TENZZA_SORT_MAX_KEYS) {
        const SortV2FilteredApi &filtered_api = GetSortV2FilteredApi();
        bool any_err_fn = false;
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (node.orders[i].expression && ExprContainsErrorFunction(*node.orders[i].expression)) {
                any_err_fn = true;
                break;
            }
        }
        if (filtered_api.Available() && !any_err_fn) {
            const uint64_t offset_m =
                (is_topn && node.has_offset && node.offset_val > 0LL)
                    ? static_cast<uint64_t>(node.offset_val)
                    : 0ULL;
            const uint64_t limit_k =
                (is_topn && node.has_limit && node.limit_val >= 0LL)
                    ? static_cast<uint64_t>(node.limit_val)
                    : input.row_count;
            if (is_topn && (offset_m >= input.row_count || limit_k == 0ULL)) {
                record_empty_sort_variant();
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }

            DeviceTable key_table;
            key_table.row_count = input.row_count;
            key_table.device_id = state.device_id;
            std::vector<TenzzaSortKeySpec> key_specs;
            key_specs.reserve(node.orders.size());

            bool keys_ok = true;
            try {
                for (size_t i = 0; i < node.orders.size(); ++i) {
                    const ExecOrderSpec &ord = node.orders[i];
                    CheckNonBinaryCollationOrThrow(*ord.expression);
                    DeviceColumn kcol = EvaluateExprOnGpu(state, input, *ord.expression,
                                                             ExprLoweringSite::PROJECTION);
                    TenzzaSortKeySpec ks;
                    std::memset(&ks, 0, sizeof(ks));
                    ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                    uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC
                                                                      : TENZZA_ORDER_ASC;
                    if (ord.null_order == OrderByNullType::NULLS_LAST ||
                        ord.null_order == OrderByNullType::ORDER_DEFAULT) {
                        fl |= TENZZA_ORDER_NULLS_LAST;
                    } else {
                        fl |= TENZZA_ORDER_NULLS_FIRST;
                    }
                    ks.order_flags = fl;
                    key_table.columns.push_back(std::move(kcol));
                    key_specs.push_back(ks);
                }
            } catch (const OutOfRangeException &) {
                keys_ok = false;
            } catch (const ConversionException &) {
                keys_ok = false;
            }

            if (keys_ok) {
                for (size_t c = 0u; c < key_table.columns.size(); ++c) {
                    if (key_table.columns[c].IsTransientDict() &&
                        !(key_table.columns[c].dict_is_canonical && key_table.columns[c].dict_is_sorted_lex)) {
                        EnsureLexSortedTransientDictOnGpu(key_table.columns[c], state.device_id);
                    }
                }
                std::vector<TenzzaColumnView> key_views;
                const TenzzaTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

                const uint64_t out_cap =
                    use_topn_mode ? std::min<uint64_t>(limit_k, input.row_count - offset_m)
                                  : input.row_count;

                TenzzaSortPlanDesc plan;
                std::memset(&plan, 0, sizeof(plan));
                plan.num_keys = static_cast<uint32_t>(key_specs.size());
                plan.stable_tiebreak = 1u;
                plan.has_limit = use_topn_mode ? 1u : 0u;
                plan.limit_k = use_topn_mode ? out_cap : 0ULL;
                plan.offset_m = use_topn_mode ? offset_m : 0ULL;
                plan.keys = &key_specs[0];

                DeviceBuffer d_out_ids(out_cap * sizeof(uint32_t), state.device_id);
                uint64_t out_count = 0ULL;
                int32_t rc = filtered_api.multi_key_filtered(
                    &key_desc, &plan, input.filter_bitmask.As<uint64_t>(),
                    d_out_ids.As<uint32_t>(), &out_count, state.device_id);
                if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
                    bool had_tdict = false;
                    for (size_t c = 0u; c < key_table.columns.size(); ++c) {
                        if (key_table.columns[c].IsTransientDict()) {
                            EnsureFlatOnGpu(key_table.columns[c], state.device_id);
                            had_tdict = true;
                        }
                    }
                    if (had_tdict) {
                        const TenzzaTableDesc flat_desc =
                            BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);
                        rc = filtered_api.multi_key_filtered(
                            &flat_desc, &plan, input.filter_bitmask.As<uint64_t>(),
                            d_out_ids.As<uint32_t>(), &out_count, state.device_id);
                    }
                }
                if (rc == TENZZA_ERR_CANCELLED) {
                    throw InterruptException();
                }
                if (rc == TENZZA_SORT_OK) {
                    if (use_topn_mode) {
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                    } else {
                        state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
                    }
                    state.RecordKernelLaunch(1ULL);
                    const uint64_t gather_off =
                        (is_topn && !use_topn_mode) ? offset_m : 0ULL;
                    if (out_count == 0ULL || gather_off >= out_count) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    const uint64_t gather_cnt =
                        (is_topn && !use_topn_mode)
                            ? std::min<uint64_t>(limit_k, out_count - gather_off)
                            : out_count;
                    if (gather_cnt == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    const int32_t *gather_ids = d_out_ids.As<int32_t>() + gather_off;
                    DeviceTable sorted;
                    sorted.row_count = gather_cnt;
                    sorted.device_id = state.device_id;
                    sorted.bindings = node.output_bindings;
                    if (node.projection_map.empty()) {
                        sorted.columns.reserve(input.columns.size());
                        for (size_t c = 0; c < input.columns.size(); ++c) {
                            sorted.columns.push_back(GatherColumn(input.columns[c], gather_ids,
                                                                  gather_cnt, false,
                                                                  state.device_id));
                        }
                    } else {
                        sorted.columns.reserve(node.projection_map.size());
                        for (size_t i = 0; i < node.projection_map.size(); ++i) {
                            const idx_t src_c = node.projection_map[i];
                            sorted.columns.push_back(GatherColumn(input.columns[src_c], gather_ids,
                                                                  gather_cnt, false,
                                                                  state.device_id));
                        }
                    }
                    return sorted;
                }
            }
        }
    }

    EnsureCompactedOnGpu(input, state.device_id);
    if (input.row_count == 0ULL) {
        record_empty_sort_variant();
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    const uint64_t offset_m =
        (is_topn && node.has_offset && node.offset_val > 0LL)
            ? static_cast<uint64_t>(node.offset_val)
            : 0ULL;
    const uint64_t limit_k =
        (is_topn && node.has_limit && node.limit_val >= 0LL)
            ? static_cast<uint64_t>(node.limit_val)
            : input.row_count;

    if (is_topn && (offset_m >= input.row_count || limit_k == 0ULL)) {
        record_empty_sort_variant();
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    if (node.orders.empty()) {
        if (is_topn) {
            return SliceTable(input, offset_m, limit_k, state.device_id);
        }
        return input;
    }

    DeviceTable key_table;
    key_table.row_count = input.row_count;
    key_table.device_id = state.device_id;
    std::vector<TenzzaSortKeySpec> key_specs;
    key_specs.reserve(node.orders.size());

    for (size_t i = 0; i < node.orders.size(); ++i) {
        const ExecOrderSpec &ord = node.orders[i];
        CheckNonBinaryCollationOrThrow(*ord.expression);
        DeviceColumn kcol =
            EvaluateExprOnGpu(state, input, *ord.expression, ExprLoweringSite::PROJECTION);
        TenzzaSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TENZZA_ORDER_NULLS_LAST;
        } else {
            fl |= TENZZA_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    CompactWideSortKeys(state, key_table, key_specs);

    // M5 Routing Hook E: for single-key short VARCHAR ORDER BY / TOP-N where NULL placement
    // matches ShortStrKey128's 0xFF NULL-last sentinel (or column has no NULLs), pack once into
    // order-preserving (hi, lo) U64 keys for fast fixed-width radix sorting.
    const bool forced_short_key = (state.forced_variant == "str.short_key128");
    if (!state.disable_specializations &&
        (state.forced_variant.empty() || forced_short_key) &&
        key_specs.size() == 1u && key_table.columns.size() == 1u &&
        key_table.columns[0].dtype == TENZZA_DTYPE_VARCHAR &&
        (key_table.row_count >= 1024ULL || forced_short_key)) {
        const uint32_t fl = key_specs[0].order_flags;
        const bool is_desc = ((fl & TENZZA_ORDER_DESC) != 0u);
        const bool nulls_last = ((fl & TENZZA_ORDER_NULLS_LAST) != 0u);
        const bool null_order_exact =
            !key_table.columns[0].has_nulls || (!is_desc && nulls_last) || (is_desc && !nulls_last);
        if (null_order_exact) {
            DeviceColumn hi_col;
            DeviceColumn lo_col;
            if (TryPackShortStringKey128OnGpu(state, key_table.columns[0], nullptr, hi_col,
                                              lo_col)) {
                key_table.columns.clear();
                key_table.columns.push_back(std::move(hi_col));
                key_table.columns.push_back(std::move(lo_col));
                key_specs.resize(2u);
                std::memset(&key_specs[0], 0, 2u * sizeof(TenzzaSortKeySpec));
                key_specs[0].col_idx = 0u;
                key_specs[0].order_flags = fl;
                key_specs[1].col_idx = 1u;
                key_specs[1].order_flags = fl;
            }
        }
    }

    for (size_t c = 0u; c < key_table.columns.size(); ++c) {
        if (key_table.columns[c].IsTransientDict() &&
            !(key_table.columns[c].dict_is_canonical && key_table.columns[c].dict_is_sorted_lex)) {
            EnsureLexSortedTransientDictOnGpu(key_table.columns[c], state.device_id);
        }
    }
    std::vector<TenzzaColumnView> key_views;
    const TenzzaTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

    TenzzaSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn_mode ? 1u : 0u;
    plan.limit_k = use_topn_mode ? limit_k : 0ULL;
    plan.offset_m = use_topn_mode ? offset_m : 0ULL;
    plan.keys = &key_specs[0];

    const uint64_t out_cap =
        use_topn_mode ? std::min<uint64_t>(limit_k, input.row_count - offset_m) : input.row_count;
    DeviceBuffer d_out_ids(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;

    bool any_tdict_key = false;
    for (size_t c = 0u; c < key_table.columns.size(); ++c) {
        if (key_table.columns[c].IsTransientDict()) {
            any_tdict_key = true;
            break;
        }
    }
    if (any_tdict_key) {
        const NativeAnalyticalApiTable &sapi = GetNativeAnalyticalApi();
        if (!sapi.HasSort()) {
            throw NotImplementedException("Native GPU sort symbol is unavailable in libtenzza_engine");
        }
        int32_t src = sapi.sort_multi_key(&key_desc, &plan, d_out_ids.As<uint32_t>(), &out_count,
                                          state.device_id);
        if (src == TENZZA_SORT_ERR_UNSUPPORTED) {
            for (size_t c = 0u; c < key_table.columns.size(); ++c) {
                if (key_table.columns[c].IsTransientDict()) {
                    EnsureFlatOnGpu(key_table.columns[c], state.device_id);
                }
            }
            const TenzzaTableDesc flat_desc =
                BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);
            DispatchSortMultiKey(flat_desc, plan, d_out_ids.As<uint32_t>(), &out_count,
                                 state.device_id);
        } else {
            ThrowOnSortStatus(src);
        }
    } else {
        DispatchSortMultiKey(key_desc, plan, d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    }
    if (use_topn_mode) {
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    } else {
        state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
    }
    state.RecordKernelLaunch(1ULL);

    const uint64_t gather_off = (is_topn && !use_topn_mode) ? offset_m : 0ULL;
    if (out_count == 0ULL || gather_off >= out_count) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    const uint64_t gather_cnt =
        (is_topn && !use_topn_mode) ? std::min<uint64_t>(limit_k, out_count - gather_off)
                                    : out_count;
    if (gather_cnt == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    const int32_t *gather_ids = d_out_ids.As<int32_t>() + gather_off;

    DeviceTable sorted;
    sorted.row_count = gather_cnt;
    sorted.device_id = state.device_id;
    sorted.bindings = node.output_bindings;

    // Input payload columns may remain zero-copy GpuColumnStore refs so GatherColumn decodes
    // ONLY `gather_cnt` winning rows (massive win for TOP_N over wide tables!).
    if (node.projection_map.empty()) {
        sorted.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            sorted.columns.push_back(
                GatherColumn(input.columns[c], gather_ids, gather_cnt, false, state.device_id));
        }
    } else {
        sorted.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_c = node.projection_map[i];
            sorted.columns.push_back(
                GatherColumn(input.columns[src_c], gather_ids, gather_cnt, false, state.device_id));
        }
    }
    return sorted;
}

} // namespace ops_detail

DeviceTable ExecuteSortOrTopNNode(ExecRuntimeState &state, const ExecNode &node) {
    if (state.disable_specializations &&
        (state.forced_variant == "sort.tiny_alu_topn" ||
         state.forced_variant == "str.short_key128" ||
         state.forced_variant == "agg.a8_unordered_limit")) {
        throw NotImplementedException(
            "INELIGIBLE_FORCED_VARIANT: " + state.forced_variant +
            " (disabled by TENZZA_DISABLE_SPECIALIZATIONS=1)");
    }
    if (!state.disable_specializations && node.kind == ExecNodeKind::TOP_N &&
        state.forced_variant != "sort.tiny_alu_topn" &&
        state.forced_variant != "str.short_key128") {
        DeviceTable fused_out;
        try {
            if (TryExecuteTopNOverAggregate(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const FlatVarcharOverflowException &) {
            // Fall through cleanly to chunked aggregate execution followed by SortV2.
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        try {
            if (TryExecuteTopNOverStoreScan(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const FlatVarcharOverflowException &) {
            // Fall through cleanly to chunked Top-N execution.
        }
#endif
        try {
            if (TryExecuteTopNOverJoin(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const FlatVarcharOverflowException &) {
            // Fall through cleanly to chunked Top-N execution.
        }
    }
    DeviceTable fallback_child;
    bool has_fallback_child = false;
    if (!state.disable_specializations && state.forced_variant != "sort.tiny_alu_topn") {
        DeviceTable fused_expr_out;
        try {
            if (TryExecuteFusedExprSortTopN(state, node, fused_expr_out, &fallback_child,
                                            &has_fallback_child)) {
                return fused_expr_out;
            }
        } catch (const FlatVarcharOverflowException &) {
            has_fallback_child = false;
        }
    }
    if (node.kind == ExecNodeKind::TOP_N && !has_fallback_child && node.has_limit &&
        node.limit_val >= 0LL && node.children.size() == 1u && node.children[0]) {
        DeviceTable part_topn_out;
        if (TryExecutePartitionedChunkedTopNOverAgg(state, node, part_topn_out)) {
            return part_topn_out;
        }
        if (ops_detail::TryExecutePartitionedTopNOverDistinctAgg(state, node, part_topn_out)) {
            return part_topn_out;
        }
    }
    if (node.kind == ExecNodeKind::TOP_N && !has_fallback_child && !node.children.empty() &&
        node.children[0]) {
        std::vector<const ExecNode *> peeled_projs;
        const ExecNode *base_child = node.children[0].get();
        while (base_child != nullptr && base_child->kind == ExecNodeKind::PROJECTION &&
               peeled_projs.size() < 4u && base_child->children.size() == 1u &&
               base_child->children[0]) {
            peeled_projs.push_back(base_child);
            base_child = base_child->children[0].get();
        }
        bool has_vxform = false;
        for (size_t p = 0u; !has_vxform && p < peeled_projs.size(); ++p) {
            for (size_t i = 0u; i < peeled_projs[p]->expressions.size(); ++i) {
                if (peeled_projs[p]->expressions[i] &&
                    ExprHasComputedVarcharTransform(*peeled_projs[p]->expressions[i], false)) {
                    has_vxform = true;
                    break;
                }
            }
        }
        for (size_t i = 0u; !has_vxform && i < node.orders.size(); ++i) {
            if (node.orders[i].expression &&
                ExprHasComputedVarcharTransform(*node.orders[i].expression, false)) {
                has_vxform = true;
            }
        }
        if (has_vxform && base_child != nullptr) {
            DeviceTable base_tbl = ExecuteExecNode(state, *base_child);
            EnsureHostTableUploadedToGpu(state, base_tbl);
            try {
                DeviceTable stage = ShareTable(base_tbl);
                for (size_t p = peeled_projs.size(); p > 0u; --p) {
                    stage = ExecuteProjectionNodeWithInput(state, *peeled_projs[p - 1u],
                                                           std::move(stage));
                }
                return ExecuteSortOrTopNOnTable(state, node, std::move(stage));
            } catch (const FlatVarcharOverflowException &) {
                DeviceTable chunked_out;
                if (TryExecuteChunkedVarcharTopNOnBase(state, node, peeled_projs, base_tbl,
                                                       chunked_out)) {
                    return chunked_out;
                }
                throw;
            }
        }
    }
    DeviceTable input = has_fallback_child
                               ? std::move(fallback_child)
                               : ExecuteExecNode(state, *node.children[0]);
    return ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

// Fuses `LIMIT [OFFSET] -> [0..4 non-throwing PROJECTION] -> ORDER_BY` into `TOP_N`,
// unlocking bounded Top-K (including RG ZoneMap Top-K + late payload materialization)
// instead of full-table sorting!
static bool TryExecuteLimitOverOrderBy(ExecRuntimeState &state, const ExecNode &limit_node,
                                       DeviceTable &out_table) {
    if (limit_node.kind != ExecNodeKind::LIMIT || !limit_node.has_limit ||
        limit_node.limit_val < 0LL ||
        (limit_node.has_offset && limit_node.offset_val < 0LL) ||
        limit_node.children.size() != 1u || !limit_node.children[0]) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu") {
        return false;
    }
    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (!pruner_helpers::IsNonThrowingPayloadExpr(*cur->expressions[i])) {
                return false;
            }
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::ORDER_BY || cur->orders.empty() ||
        cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }

    ExecNode synth_topn;
    synth_topn.kind = ExecNodeKind::TOP_N;
    synth_topn.original_type = LogicalOperatorType::LOGICAL_TOP_N;
    synth_topn.output_bindings = cur->output_bindings;
    synth_topn.output_types = cur->output_types;
    synth_topn.projection_map = cur->projection_map;
    synth_topn.children = cur->children;
    synth_topn.has_limit = true;
    synth_topn.limit_val = limit_node.limit_val;
    synth_topn.has_offset = limit_node.has_offset;
    synth_topn.offset_val = limit_node.has_offset ? limit_node.offset_val : 0LL;
    synth_topn.orders.reserve(cur->orders.size());
    for (size_t i = 0u; i < cur->orders.size(); ++i) {
        if (!cur->orders[i].expression) {
            return false;
        }
        ExecOrderSpec os;
        os.type = cur->orders[i].type;
        os.null_order = cur->orders[i].null_order;
        os.expression = cur->orders[i].expression->Copy();
        synth_topn.orders.push_back(std::move(os));
    }

    DeviceTable stage = ExecuteSortOrTopNNode(state, synth_topn);
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        if (stage.row_count == 0ULL) {
            stage = MakeEmptyTableFromSchema(proj_chain[p - 1u]->output_types,
                                             proj_chain[p - 1u]->output_bindings, state.device_id);
        } else {
            EnsureHostTableUploadedToGpu(state, stage);
            stage = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(stage));
        }
    }
    stage.bindings = limit_node.output_bindings;
    out_table = std::move(stage);
    return true;
}

DeviceTable ExecuteLimitNode(ExecRuntimeState &state, const ExecNode &node) {
    if (state.disable_specializations &&
        (state.forced_variant == "agg.a8_unordered_limit" ||
         state.forced_variant == "limit.unordered_fast")) {
        throw NotImplementedException(
            "INELIGIBLE_FORCED_VARIANT: " + state.forced_variant +
            " (disabled by TENZZA_DISABLE_SPECIALIZATIONS=1)");
    }
    {
        DeviceTable fused_out;
        if (TryExecuteLimitOverOrderBy(state, node, fused_out)) {
            return fused_out;
        }
        try {
            if (TryExecuteLimitOverAggregate(state, node, fused_out)) {
                return fused_out;
            }
        } catch (const FlatVarcharOverflowException &) {
            // Fall through cleanly to chunked aggregate execution followed by LIMIT slice.
        }
        if (TryExecuteEarlyStopDistinctLimit(state, node, fused_out)) {
            return fused_out;
        }
        if (!state.disable_specializations && TryExecuteEarlyStopScanLimit(state, node, fused_out)) {
            return fused_out;
        }
    }
    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    const uint64_t off = (node.has_offset && node.offset_val > 0LL)
                             ? static_cast<uint64_t>(node.offset_val)
                             : 0ULL;
    const uint64_t lim = (node.has_limit && node.limit_val >= 0LL)
                             ? static_cast<uint64_t>(node.limit_val)
                             : input.row_count;
    if (IsHostBackedTable(input)) {
        shared_ptr<ColumnDataCollection> in_coll = GetHostBackedCollection(state, input);
        if (in_coll) {
            shared_ptr<ColumnDataCollection> sliced =
                make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, in_coll->Types());
            if (off < input.row_count && lim > 0ULL) {
                const uint64_t want_end = std::min<uint64_t>(input.row_count, off + lim);
                ColumnDataScanState scan_state;
                in_coll->InitializeScan(scan_state);
                DataChunk chunk;
                in_coll->InitializeScanChunk(chunk);
                ColumnDataAppendState append_state;
                sliced->InitializeAppend(append_state);
                uint64_t row_cursor = 0ULL;
                while (in_coll->Scan(scan_state, chunk) && row_cursor < want_end) {
                    const uint64_t csz = static_cast<uint64_t>(chunk.size());
                    const uint64_t cend = row_cursor + csz;
                    if (cend > off) {
                        const uint64_t lo = (off > row_cursor) ? (off - row_cursor) : 0ULL;
                        const uint64_t hi = std::min<uint64_t>(csz, want_end - row_cursor);
                        if (lo == 0ULL && hi == csz) {
                            sliced->Append(append_state, chunk);
                        } else {
                            chunk.Slice(static_cast<idx_t>(lo), static_cast<idx_t>(hi - lo));
                            chunk.Flatten();
                            sliced->Append(append_state, chunk);
                        }
                    }
                    row_cursor = cend;
                }
            }
            return MakeHostBackedTable(state, sliced, node.output_bindings);
        }
        EnsureHostTableUploadedToGpu(state, input);
    }
    return SliceTable(input, off, lim, state.device_id);
}

DeviceTable ExecuteDistinctNode(ExecRuntimeState &state, const ExecNode &node) {
    const bool has_distinct_order_by = !node.orders.empty();
    // A2.8b (1): Plain DISTINCT -> synthesize 0-agg AGGREGATE and dispatch
    // `TryExecuteFusedExprAggregate` (fallback: `ExecuteAggregateNodeImpl`), unlocking whole-stage
    // E5 Scan -> Filter -> Expr -> Distinct, ZoneMap pruning, Mode F0 bitmask, 1..8 keys, Dict-Lift.
    if (!state.disable_specializations && !has_distinct_order_by) {
        DeviceTable plain_dist_out;
        if (TryExecutePlainDistinctAsFusedAgg(state, node, plain_dist_out)) {
            return plain_dist_out;
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        // A2.8b (2): DISTINCT ON over [PROJ*] -> [FILTER] -> SEQ_SCAN -> run grouped agg / E5 on
        // ONLY key columns requesting `d_rep_row_ids_out`, then late-materialize wide payload
        // columns ONLY for the `G` distinct representative row IDs!
        DeviceTable dist_on_out;
        if (TryExecuteDistinctOnOverStoreScan(state, node, dist_on_out)) {
            return dist_on_out;
        }
#endif
    }
#ifdef TENZZA_PACKED_VARCHAR_130
    if (!state.disable_specializations && has_distinct_order_by) {
        DeviceTable ord_store_out;
        if (ops_detail::TryExecuteOrderedDistinctOnOverStoreScan(state, node, ord_store_out)) {
            return ord_store_out;
        }
    }
#endif

    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }
    if (!state.disable_specializations && has_distinct_order_by) {
        DeviceTable ord_arg_out;
        if (ops_detail::TryExecuteOrderedDistinctOnAsArgMinMax(state, node, input, ord_arg_out)) {
            return ord_arg_out;
        }
    }
    if (has_distinct_order_by) {
        if (input.has_filter_bitmask) {
            EnsureCompactedOnGpu(input, state.device_id);
            if (input.row_count == 0ULL) {
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                state.device_id);
            }
        }
        if (input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw NotImplementedException("DISTINCT ON with ORDER BY exceeds 2B rows on GPU");
        }
        ExecNode sort_node;
        sort_node.kind = ExecNodeKind::ORDER_BY;
        sort_node.output_types = node.children[0]->output_types;
        sort_node.output_bindings = input.bindings;
        sort_node.orders.reserve(node.orders.size());
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            ExecOrderSpec spec;
            spec.type = node.orders[i].type;
            spec.null_order = node.orders[i].null_order;
            spec.expression = node.orders[i].expression->Copy();
            sort_node.orders.push_back(std::move(spec));
        }
        input = ExecuteSortOrTopNOnTable(state, sort_node, std::move(input));
        if (input.row_count == 0ULL) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                            state.device_id);
        }
    }

    if (node.expressions.empty()) {
        std::vector<idx_t> all_cols;
        all_cols.reserve(input.columns.size());
        for (idx_t c = 0; c < input.columns.size(); ++c) {
            all_cols.push_back(c);
        }
        DeviceTable dedup = DeduplicateTableOnGpu(state, input, all_cols);
        dedup.bindings = node.output_bindings;
        return dedup;
    }

    // Evaluate explicit distinct target expressions into a working key table while keeping
    // any lazy filter bitmask attached so `grouped_agg_v2` avoids eager full-table compaction.
    if (input.has_filter_bitmask) {
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i] && ExprContainsErrorFunction(*node.expressions[i])) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                break;
            }
        }
    }

    DeviceTable key_table;
    std::vector<TenzzaAggKeySpec> key_specs;
    for (int eval_pass = 0; eval_pass < 2; ++eval_pass) {
        try {
            key_table = DeviceTable();
            key_table.row_count = input.row_count;
            key_table.device_id = state.device_id;
            ShareFilterBitmaskMeta(input, key_table);
            key_specs.clear();
            key_specs.reserve(node.expressions.size());
            for (size_t i = 0; i < node.expressions.size(); ++i) {
                CheckNonBinaryCollationOrThrow(*node.expressions[i]);
                DeviceColumn kcol = EvaluateExprOnGpu(state, input, *node.expressions[i],
                                                         ExprLoweringSite::GROUP_BY_KEY);
                TenzzaAggKeySpec ks;
                std::memset(&ks, 0, sizeof(ks));
                ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                key_table.columns.push_back(std::move(kcol));
                key_specs.push_back(ks);
            }
            break;
        } catch (const OutOfRangeException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                continue;
            }
            throw;
        } catch (const ConversionException &) {
            if (eval_pass == 0 && input.has_filter_bitmask) {
                EnsureCompactedOnGpu(input, state.device_id);
                if (input.row_count == 0ULL) {
                    return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                    state.device_id);
                }
                continue;
            }
            throw;
        }
    }

    if (key_specs.size() > TENZZA_AGG_MAX_KEYS) {
        auto rank = AssignCompositeGroupIdsHash(state, key_table.columns);
        key_table.columns.clear();
        key_table.columns.push_back(std::move(rank));
        key_specs.assign(1u, TenzzaAggKeySpec{});
    }
    std::vector<TenzzaAggSpec> agg_specs(1);
    std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    std::vector<LogicalType> agg_types;
    std::vector<TenzzaDType> agg_dtypes;
    if (has_distinct_order_by) {
        DeviceColumn row_idx_col;
        row_idx_col.logical_type = LogicalType::INTEGER;
        row_idx_col.dtype = TENZZA_DTYPE_I32;
        row_idx_col.row_count = input.row_count;
        row_idx_col.device_id = state.device_id;
        row_idx_col.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id);
        agg_specs[0].agg_op = TENZZA_AGG_OP_MIN;
        agg_specs[0].value_col_idx = static_cast<uint32_t>(key_table.columns.size());
        key_table.columns.push_back(std::move(row_idx_col));
        agg_types.push_back(LogicalType::INTEGER);
        agg_dtypes.push_back(TENZZA_DTYPE_I32);
    } else {
        agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        agg_types.push_back(LogicalType::BIGINT);
        agg_dtypes.push_back(TENZZA_DTYPE_I64);
    }
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    const uint64_t eff_rows = ObserveEffectiveRows(state, input);
    const int32_t aqe_variant = SelectDistinctVariantAqe(state, key_table, eff_rows);
    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    bool aqe_unsup = false;
    RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                           agg_vcaps, aqe_variant, false, nullptr, d_rep_row_ids, out_key_cols,
                           out_agg_cols, res_desc, nullptr, nullptr, nullptr,
                           (aqe_variant != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty())
                               ? &aqe_unsup
                               : nullptr);
    if (aqe_unsup) {
        RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                               agg_vcaps, TENZZA_AGG_VARIANT_AUTO, false, nullptr, d_rep_row_ids,
                               out_key_cols, out_agg_cols, res_desc);
    }

    if (res_desc.out_num_groups == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    const int32_t *gather_row_ids =
        has_distinct_order_by ? out_agg_cols[0].data.As<int32_t>() : d_rep_row_ids.As<int32_t>();
    DeviceTable out = GatherTable(input, gather_row_ids,
                                        res_desc.out_num_groups, false, state.device_id);
    out.bindings = node.output_bindings;
    return out;
}

DeviceTable ExecuteSortOrTopNNodeOnTable(ExecRuntimeState &state, const ExecNode &node,
                                            DeviceTable input) {
    return ExecuteSortOrTopNOnTable(state, node, std::move(input));
}

} // namespace tenzza
} // namespace duckdb
