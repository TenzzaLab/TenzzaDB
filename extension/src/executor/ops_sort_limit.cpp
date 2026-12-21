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

} // namespace

namespace ops_detail {

// Defined in ops_common.cpp (M5 Routing Hook E).
bool TryPackShortStringKey128OnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                   const uint64_t *d_filter_bits_or_null,
                                   DeviceColumn &out_hi_col, DeviceColumn &out_lo_col);

DeviceTable ExecuteSortOrTopNOnTable(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable input) {
    if (IsHostBackedTable(input)) {
        DeviceTable host_sorted;
        if (TryExecuteTinyHostSortOrTopN(state, node, input, host_sorted)) {
            return host_sorted;
        }
        EnsureHostTableUploadedToGpu(state, input);
    }

    // M5 Routing Hook D: try TinyAlu Top-N FIRST (zero-mat fixed/expr sort keys + FIXED_COMP),
    // falling back seamlessly on TENZZA_SORT_ERR_UNSUPPORTED.
    {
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

    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const bool force_full_sort = (state.forced_variant == "sort.v2_multi_key_gpu");
    const bool use_topn_mode = is_topn && !force_full_sort;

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
                    if (out_count == 0ULL) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                        state.device_id);
                    }
                    DeviceTable sorted;
                    sorted.row_count = out_count;
                    sorted.device_id = state.device_id;
                    sorted.bindings = node.output_bindings;
                    if (node.projection_map.empty()) {
                        sorted.columns.reserve(input.columns.size());
                        for (size_t c = 0; c < input.columns.size(); ++c) {
                            sorted.columns.push_back(GatherColumn(input.columns[c],
                                                                     d_out_ids.As<int32_t>(),
                                                                     out_count, false,
                                                                     state.device_id));
                        }
                    } else {
                        sorted.columns.reserve(node.projection_map.size());
                        for (size_t i = 0; i < node.projection_map.size(); ++i) {
                            const idx_t src_c = node.projection_map[i];
                            sorted.columns.push_back(GatherColumn(input.columns[src_c],
                                                                     d_out_ids.As<int32_t>(),
                                                                     out_count, false,
                                                                     state.device_id));
                        }
                    }
                    if (is_topn && !use_topn_mode) {
                        return SliceTable(sorted, offset_m, limit_k, state.device_id);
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

    DeviceTable sorted;
    sorted.row_count = out_count;
    sorted.device_id = state.device_id;
    sorted.bindings = node.output_bindings;

    // Input payload columns may remain zero-copy GpuColumnStore refs so GatherColumn decodes
    // ONLY `out_count` output rows (massive win for TOP_N over wide tables!).
    if (node.projection_map.empty()) {
        sorted.columns.reserve(input.columns.size());
        for (size_t c = 0; c < input.columns.size(); ++c) {
            sorted.columns.push_back(GatherColumn(input.columns[c], d_out_ids.As<int32_t>(),
                                                     out_count, false, state.device_id));
        }
    } else {
        sorted.columns.reserve(node.projection_map.size());
        for (size_t i = 0; i < node.projection_map.size(); ++i) {
            const idx_t src_c = node.projection_map[i];
            sorted.columns.push_back(GatherColumn(input.columns[src_c], d_out_ids.As<int32_t>(),
                                                     out_count, false, state.device_id));
        }
    }

    if (is_topn && !use_topn_mode) {
        return SliceTable(sorted, offset_m, limit_k, state.device_id);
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
    DeviceTable input = ExecuteExecNode(state, *node.children[0]);
    EnsureHostTableUploadedToGpu(state, input);
    if (input.row_count == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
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
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;

    std::vector<LogicalType> agg_types;
    agg_types.push_back(LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes;
    agg_dtypes.push_back(TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps;
    agg_vcaps.push_back(0ULL);

    DeviceBuffer d_rep_row_ids;
    std::vector<DeviceColumn> out_key_cols;
    std::vector<DeviceColumn> out_agg_cols;
    TenzzaAggResultDesc res_desc;
    RunGroupedAggWithRetry(state, key_table, key_specs, agg_specs, agg_types, agg_dtypes,
                           agg_vcaps, TENZZA_AGG_VARIANT_AUTO, false, nullptr, d_rep_row_ids,
                           out_key_cols, out_agg_cols, res_desc);

    if (res_desc.out_num_groups == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    DeviceTable out = GatherTable(input, d_rep_row_ids.As<int32_t>(),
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
