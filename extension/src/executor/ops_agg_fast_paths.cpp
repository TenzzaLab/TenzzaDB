// SPDX-License-Identifier: Apache-2.0
// Metadata COUNT(*), filtered store COUNT(*), and NDV estimation.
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
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "executor/expr_eval_ext.hpp"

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

bool TryTzdbMetadataCountStar(ExecRuntimeState &state, const ExecNode &node,
                              DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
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

    const ExecNode &scan_node = *node.children[0];
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data ||
        !scan_node.expressions.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            if (TenzzaIsReadOnlyCheckpointedTable(state.exec_ctx.client, dt)) {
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
        if (!TenzzaExtractSingleIntFilter(*tf_entry.second, pred_op, cmp_val)) {
            return false;
        }
        RgPredOp rg_op = RG_PRED_UNKNOWN_KEEP;
        if (pred_op == TENZZA_PRED_NE) rg_op = RG_PRED_NE;
        else if (pred_op == TENZZA_PRED_EQ) rg_op = RG_PRED_EQ;
        else if (pred_op == TENZZA_PRED_GT) rg_op = RG_PRED_GT;
        else if (pred_op == TENZZA_PRED_LT) rg_op = RG_PRED_LT;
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
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, out_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), out_types);
    ch.SetCardinality(1u);
    ch.SetValue(0u, 0u, Value::BIGINT(static_cast<int64_t>(matched)));
    one_row->Append(ch);
    out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
    return true;
}

} // namespace ops_detail

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

bool RewriteColRefToRef0InPlace(unique_ptr<Expression> &expr_ptr,
                                const std::unordered_set<uint64_t> &allowed_bindings,
                                const LogicalType &col_type) {
    if (!expr_ptr) {
        return false;
    }
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || allowed_bindings.find(PackBindingKey(cr.binding)) == allowed_bindings.end()) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(col_type, 0);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RewriteColRefToRef0InPlace(child, allowed_bindings, col_type)) {
            ok = false;
        }
    });
    return ok;
}

bool IsDirectRef0(const Expression &expr) {
    return expr.GetExpressionClass() == ExpressionClass::BOUND_REF &&
           expr.Cast<BoundReferenceExpression>().index == 0;
}

bool IsConstEmptyVarchar(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
    return !ce.value.IsNull() && ce.value.type().id() == LogicalTypeId::VARCHAR &&
           StringValue::Get(ce.value).empty();
}

} // namespace

namespace ops_detail {

// Inspects all scan table_filters, scan residual expressions, and optional stacked FILTER
// expressions. Succeeds iff every predicate references ONLY one VARCHAR base column (matching
// `required_cidx_or_null` if provided) and decomposes into optional `col <> ''` and/or at most
// one S1 string predicate (LIKE/ILIKE/CONTAINS/PREFIX/SUFFIX/EQ/NEQ/LT/LE/GT/GE).
bool TryExtractSingleVarcharS1Filter(const StoreScanSource &src, const ExecNode &scan_node,
                                     const ExecNode *mid_filter_or_null,
                                     const std::vector<StoreColSpec> &scan_out_specs,
                                     const StoreColSpec *required_col_or_null,
                                     bool allow_order_ops,
                                     SingleVarcharS1FilterInfo &out) {
    out = SingleVarcharS1FilterInfo();
    if (required_col_or_null != nullptr) {
        if (!required_col_or_null->is_varchar || required_col_or_null->is_row_id) {
            return false;
        }
        out.has_col = true;
        out.col_spec = *required_col_or_null;
    }

    auto bind_col = [&](const StoreColSpec &sp) -> bool {
        if (!sp.is_varchar || sp.is_row_id) {
            return false;
        }
        if (!out.has_col) {
            out.has_col = true;
            out.col_spec = sp;
            return true;
        }
        return out.col_spec.cidx == sp.cidx;
    };

    const bool pushdown_proj = scan_node.table_function.projection_pushdown;
    vector<unique_ptr<Expression>> raw_preds;

    // 1. Pushed TableFilterSet
    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) {
                continue;
            }
            if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                return false;
            }
            const idx_t rel_col = it->first;
            if (rel_col >= scan_node.column_ids.size()) {
                return false;
            }
            StoreColSpec sp;
            if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) || !bind_col(sp)) {
                return false;
            }
            unique_ptr<Expression> ref0 = make_uniq<BoundReferenceExpression>(sp.logical_type, 0);
            bool tf_noop = false;
            unique_ptr<Expression> fexpr =
                TableFilterToGpuExpression(*it->second, *ref0, 0, tf_noop);
            if (tf_noop) {
                continue;
            }
            if (!fexpr) {
                return false;
            }
            raw_preds.push_back(std::move(fexpr));
        }
    }

    // 2. Scan residual expressions (BoundReferenceExpression -> scan output)
    if (!scan_node.expressions.empty()) {
        std::unordered_set<uint64_t> dummy_b;
        std::unordered_set<idx_t> ref_idxs;
        bool bad = false;
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            if (!scan_node.expressions[i] ||
                !CollectExprRefsRecursive(*scan_node.expressions[i], dummy_b, ref_idxs, bad) ||
                bad || !dummy_b.empty()) {
                return false;
            }
        }
        std::unordered_map<idx_t, idx_t> remap_to_0;
        for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin(); it != ref_idxs.end();
             ++it) {
            const idx_t scan_out_col = *it;
            StoreColSpec sp;
            if (!pushdown_proj) {
                if (!TryResolveStoreColByPrimaryIdx(src, scan_out_col, sp)) {
                    return false;
                }
            } else if (!scan_node.projection_ids.empty()) {
                if (scan_out_col >= scan_node.projection_ids.size()) {
                    return false;
                }
                const idx_t rel_col = scan_node.projection_ids[scan_out_col];
                if (rel_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp)) {
                    return false;
                }
            } else {
                if (scan_out_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[scan_out_col], sp)) {
                    return false;
                }
            }
            if (!bind_col(sp)) {
                return false;
            }
            remap_to_0[scan_out_col] = 0;
        }
        for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
            unique_ptr<Expression> cp = scan_node.expressions[i]->Copy();
            if (!RemapBoundRefsInPlace(*cp, remap_to_0)) {
                return false;
            }
            raw_preds.push_back(std::move(cp));
        }
    }

    // 3. Optional stacked FILTER node expressions (BoundColumnRefExpression -> scan_node.output_bindings)
    if (mid_filter_or_null != nullptr && !mid_filter_or_null->expressions.empty()) {
        std::unordered_map<uint64_t, size_t> scan_bind_to_out;
        for (size_t i = 0u; i < scan_node.output_bindings.size() && i < scan_out_specs.size(); ++i) {
            scan_bind_to_out[PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> extra_binds;
        std::unordered_set<idx_t> extra_refs;
        bool bad = false;
        for (size_t i = 0u; i < mid_filter_or_null->expressions.size(); ++i) {
            if (!mid_filter_or_null->expressions[i] ||
                !CollectExprRefsRecursive(*mid_filter_or_null->expressions[i], extra_binds,
                                          extra_refs, bad) ||
                bad || !extra_refs.empty()) {
                return false;
            }
        }
        for (std::unordered_set<uint64_t>::const_iterator it = extra_binds.begin();
             it != extra_binds.end(); ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator oit = scan_bind_to_out.find(*it);
            if (oit == scan_bind_to_out.end() || !bind_col(scan_out_specs[oit->second])) {
                return false;
            }
        }
        if (!out.has_col) {
            return false;
        }
        for (size_t i = 0u; i < mid_filter_or_null->expressions.size(); ++i) {
            unique_ptr<Expression> cp = mid_filter_or_null->expressions[i]->Copy();
            if (!RewriteColRefToRef0InPlace(cp, extra_binds, out.col_spec.logical_type)) {
                return false;
            }
            raw_preds.push_back(std::move(cp));
        }
    }

    if (raw_preds.empty()) {
        return true;
    }
    if (!out.has_col) {
        return false;
    }

    CheckNonBinaryCollationInTypeOrThrow(out.col_spec.logical_type);
    std::vector<const Expression *> flat;
    flat.reserve(raw_preds.size());
    for (size_t i = 0u; i < raw_preds.size(); ++i) {
        if (raw_preds[i]) {
            FlattenAndExprsForPrune(*raw_preds[i], flat);
        }
    }

    bool saw_is_not_null = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        const Expression *e = flat[i];
        if (!e || e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*e);

        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const BoundOperatorExpression &op = e->Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] && IsDirectRef0(*op.children[0])) {
                saw_is_not_null = true;
                continue;
            }
            return false;
        }

        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
            e->GetExpressionType() == ExpressionType::COMPARE_NOTEQUAL) {
            const BoundComparisonExpression &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right &&
                ((IsDirectRef0(*cmp.left) && IsConstEmptyVarchar(*cmp.right)) ||
                 (IsDirectRef0(*cmp.right) && IsConstEmptyVarchar(*cmp.left)))) {
                out.has_neq_empty = true;
                continue;
            }
        }

        if (out.has_s1_pred) {
            return false;
        }
        ExprLoweringOptions opts;
        opts.site = ExprLoweringSite::WHERE_FILTER;
        opts.is_compressed_storage = true;
        opts.external_input_types.push_back(out.col_spec.logical_type);
        LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*e, opts);
        if (!lowered.ok) {
            if (lowered.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION)) {
                MapExprEngineStatusToDuckDBException(lowered.fail_code, "s1_local_dict_filter");
            }
            return false;
        }
        if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
            lowered.program.num_instructions != 1u ||
            lowered.program.instructions[0].opcode != TENZZA_EOP_STRING_PRED_REF) {
            return false;
        }
        const LoweredStringOp &sop = lowered.string_ops[0];
        const bool is_basic_pred =
            (sop.op_kind == TENZZA_STR_OP_EQ || sop.op_kind == TENZZA_STR_OP_NEQ ||
             sop.op_kind == TENZZA_STR_OP_CONTAINS || sop.op_kind == TENZZA_STR_OP_PREFIX ||
             sop.op_kind == TENZZA_STR_OP_SUFFIX ||
             sop.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT);
        const bool is_order_pred =
            (sop.op_kind == TENZZA_STR_OP_LT || sop.op_kind == TENZZA_STR_OP_LE ||
             sop.op_kind == TENZZA_STR_OP_GT || sop.op_kind == TENZZA_STR_OP_GE);
        if (!is_basic_pred && !(allow_order_ops && is_order_pred)) {
            return false;
        }
        out.has_s1_pred = true;
        out.s1_op = sop;
    }

    if (saw_is_not_null && !out.has_neq_empty && !out.has_s1_pred) {
        return false;
    }
    return true;
}

// Fast GPU ungrouped COUNT(*) directly over filtered GpuColumnStore scans: evaluates only the
// filter predicate(s) into a BOOL mask and reduces true bits via A0 without allocating a
// row-index buffer or gathering/copying any unused payload/VARCHAR column.
bool TryStoreFilteredCountStar(ExecRuntimeState &state, const ExecNode &node,
                               DeviceTable &out_table) {
    if (state.disable_specializations) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle") {
        return false;
    }
    if (!node.groups.empty() || node.expressions.empty() ||
        node.output_types.size() != node.expressions.size() ||
        node.output_bindings.size() != node.expressions.size() ||
        node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
            !(lname == "count_star" || (lname == "count" && agg.children.empty())) ||
            agg.return_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
    }

    // Peel only pure pass-through/constant PROJECTION layers (never throw-capable expressions).
    const ExecNode *cur = node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            const ExpressionClass cls = cur->expressions[i]->GetExpressionClass();
            if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
                cls != ExpressionClass::BOUND_CONSTANT) {
                return false;
            }
        }
        cur = cur->children[0].get();
    }

    const ExecNode *mid_filter = nullptr;
    const ExecNode *scan_node = nullptr;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN) {
        scan_node = cur;
    } else if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
               cur->children[0] && cur->children[0]->kind == ExecNodeKind::SEQ_SCAN) {
        mid_filter = cur;
        scan_node = cur->children[0].get();
    } else {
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

    // Zero-copy S1 LocalDict predicate-count fast path (eliminates 100 MB BOOL broadcast & A0 pass).
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    if (s1_api.HasCountPred()) {
        SingleVarcharS1FilterInfo finfo;
        if (TryExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, nullptr,
                                            /*allow_order_ops=*/true, finfo) &&
            finfo.has_col && (finfo.has_s1_pred != finfo.has_neq_empty)) {
            std::unordered_map<uint32_t, DeviceColumn> s1_refs;
            std::vector<StoreColSpec> one_spec(1u, finfo.col_spec);
            if (EnsureStoreBaseColumnRefs(state, src, one_spec, s1_refs)) {
                std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
                    s1_refs.find(finfo.col_spec.cidx);
                if (rit != s1_refs.end() && rit->second.IsDirectStoreRef() &&
                    rit->second.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
                    TenzzaColumnView str_view = rit->second.MakeView();
                    LoweredStringOp eff_op;
                    if (finfo.has_s1_pred) {
                        eff_op = finfo.s1_op;
                    } else {
                        eff_op.op_kind = TENZZA_STR_OP_NEQ;
                        eff_op.has_like_desc = true;
                        eff_op.like_desc.num_segments = 0u;
                        eff_op.like_desc.anchored_start = 1u;
                        eff_op.like_desc.anchored_end = 1u;
                        eff_op.like_desc.negated = 1u;
                        eff_op.like_desc.collation_is_non_binary = 0u;
                        eff_op.SyncPointers();
                    }
                    TenzzaLikePatternDesc pat_desc = eff_op.BuildLikeDesc();
                    pat_desc.collation_is_non_binary = 0u;
                    uint64_t fast_count = 0ULL;
                    const int32_t s1_rc = s1_api.count_pred(
                        &str_view, static_cast<int32_t>(eff_op.op_kind),
                        eff_op.has_like_desc ? &pat_desc : nullptr, &fast_count, state.device_id);
                    if (s1_rc == TENZZA_STRING_OK) {
                        state.RecordKernelLaunch(1ULL);
                        state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
                        shared_ptr<ColumnDataCollection> one_row =
                            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                                  node.output_types);
                        DataChunk ch;
                        ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
                        ch.SetCardinality(1u);
                        const Value matched_val = Value::BIGINT(static_cast<int64_t>(fast_count));
                        for (size_t a = 0u; a < node.expressions.size(); ++a) {
                            ch.SetValue(a, 0u, matched_val);
                        }
                        one_row->Append(ch);
                        out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
                        return true;
                    }
                    if (s1_rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
                        MapStringEngineStatusToDuckDBException(s1_rc, "s1_local_dict_count_pred");
                    }
                }
            }
        }
    }

    // Streaming O(|dict|) COUNT(*) for a single-column computed-VARCHAR ExpressionFilter pushed
    // into SEQ_SCAN (e.g., `contains(regexp_replace(URL, ...), 'X')`), skipping non-zero-intermediate
    // 100M-row materialization while zero-intermediate fused chains keep the 1-pass Hybrid path.
    if (mid_filter == nullptr && scan_node->expressions.empty() &&
        scan_node->table_filters != nullptr &&
        scan_node->table_filters->filters.size() == 1u && state.forced_variant.empty()) {
        const auto &tf_kv = *scan_node->table_filters->filters.begin();
        const idx_t scan_col_pos = tf_kv.first;
        const TableFilter *tf = tf_kv.second.get();
        StoreColSpec col_spec;
        if (tf != nullptr && tf->filter_type == TableFilterType::EXPRESSION_FILTER &&
            scan_col_pos < scan_node->column_ids.size() &&
            TryResolveStoreColSpec(src, scan_node->column_ids[scan_col_pos], col_spec) &&
            !col_spec.is_row_id && col_spec.dtype == TENZZA_DTYPE_VARCHAR) {
            const ExpressionFilter &ef = tf->Cast<ExpressionFilter>();
            if (ef.expr && !IsZeroIntermediateFusedVarcharExpr(*ef.expr) &&
                ExprHasComputedVarcharTransform(*ef.expr, false)) {
                std::unordered_map<uint32_t, DeviceColumn> d_refs;
                std::vector<StoreColSpec> one_spec(1u, col_spec);
                if (EnsureStoreBaseColumnRefs(state, src, one_spec, d_refs)) {
                    auto rit = d_refs.find(col_spec.cidx);
                    uint64_t dict_matched = 0ULL;
                    if (rit != d_refs.end() &&
                        TryCountSingleVarcharDictExprFilter(state, rit->second, *ef.expr,
                                                            dict_matched)) {
                        state.RecordVariant("agg.a3_compressed_preagg", "ungrouped_fixed_aggregate");
                        shared_ptr<ColumnDataCollection> one_row =
                            make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                                  node.output_types);
                        DataChunk ch;
                        ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
                        ch.SetCardinality(1u);
                        const Value matched_val = Value::BIGINT(static_cast<int64_t>(dict_matched));
                        for (size_t a = 0u; a < node.expressions.size(); ++a) {
                            ch.SetValue(a, 0u, matched_val);
                        }
                        one_row->Append(ch);
                        out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
                        return true;
                    }
                }
            }
        }
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) {
        return false;
    }

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    DeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving,
                                            &pred_col, /*skip_select_nonzero=*/true,
                                            /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/false,
                                            &direct_bitmask)) {
        return false;
    }

    uint64_t matched = src.total_rows;
    if (has_sel) {
        if (!direct_bitmask.Empty()) {
            if (!TryCountBitmaskSetBitsOnGpu(state, direct_bitmask, src.total_rows, matched)) {
                return false;
            }
        } else if (pred_col.row_count == 0ULL) {
            // Exact surviving count already computed by ZoneMap pruning or direct row-ID cascade.
            matched = surviving;
        } else {
            if (pred_col.dtype != TENZZA_DTYPE_BOOL || pred_col.row_count != src.total_rows) {
                return false;
            }
            if (!TryCountBoolTrueOnGpu(state, pred_col, matched)) {
                return false;
            }
        }
    }

    state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate");
    shared_ptr<ColumnDataCollection> one_row =
        make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    ch.SetCardinality(1u);
    const Value matched_val = Value::BIGINT(static_cast<int64_t>(matched));
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        ch.SetValue(a, 0u, matched_val);
    }
    one_row->Append(ch);
    out_table = MakeHostBackedTable(state, one_row, node.output_bindings);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

// Estimates grouped-aggregation distinct group count from DuckDB optimizer cardinality and
// `.tzdb` per-RG ZoneMap `distinct_count` / integer range bounds to size attempt-0 hash tables
// accurately without multi-pass 100M-row retries.
uint64_t EstimateKeyExprsNdv(ExecRuntimeState &state, const ExecNode *child_node,
                             const std::vector<const Expression *> &key_exprs,
                             uint64_t input_row_count, uint64_t opt_card_hint) {
    if (key_exprs.empty() || input_row_count == 0ULL) {
        return 1ULL;
    }
    uint64_t est = 0ULL;
    if (opt_card_hint > 0ULL) {
        est = std::min<uint64_t>(input_row_count, opt_card_hint);
    }

    // Refine 1..N-key estimates using static expression domain bounds (works identically after
    // scans, JOINs, CTEs, and subqueries) and, when a `.tzdb` scan sits below the projection/filter
    // chain, `.tzdb` ZoneMap distinct_count, integer range span, and DATE_TRUNC bucket bounds.
    const ExecNode *cur = child_node;
    bool has_intervening_filter = false;
    std::vector<const ExecNode *> proj_chain;
    while (cur != nullptr) {
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0]) {
                cur = nullptr;
                break;
            }
            proj_chain.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) {
                cur = nullptr;
                break;
            }
            has_intervening_filter = true;
            cur = cur->children[0].get();
        } else {
            break;
        }
    }

    std::shared_ptr<TzdbTableHandle> tz;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data) {
        if ((cur->table_filters && !cur->table_filters->filters.empty()) ||
            !cur->expressions.empty()) {
            has_intervening_filter = true;
        }
        tz = GetTzdbHandleFromBindData(cur->bind_data.get());
        if (!tz && cur->table_function.name == "seq_scan") {
            TableScanBindData &bind = cur->bind_data->Cast<TableScanBindData>();
            if (bind.table.IsDuckTable()) {
                tz = TzdbRegistry::Instance().FindForDuckTable(
                    state.exec_ctx.client, bind.table.Cast<DuckTableEntry>());
            }
        }
        if (tz && tz->rg_count() == 0u) {
            tz.reset();
        }
    }

    auto is_const_branch = [](const Expression *b) -> bool {
        for (int depth = 0; depth < 8 && b != nullptr; ++depth) {
            if (b->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                return true;
            }
            if (b->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                b = b->Cast<BoundCastExpression>().child.get();
                continue;
            }
            break;
        }
        return false;
    };

    auto try_get_small_int_const = [](const Expression *c, int64_t &out_val) -> bool {
        for (int depth = 0; depth < 4 && c != nullptr; ++depth) {
            if (c->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &v = c->Cast<BoundConstantExpression>().value;
                if (v.IsNull()) {
                    return false;
                }
                const LogicalTypeId vid = v.type().id();
                if (vid == LogicalTypeId::TINYINT || vid == LogicalTypeId::SMALLINT ||
                    vid == LogicalTypeId::INTEGER || vid == LogicalTypeId::BIGINT) {
                    out_val = v.GetValue<int64_t>();
                    return true;
                }
                if (vid == LogicalTypeId::UTINYINT || vid == LogicalTypeId::USMALLINT ||
                    vid == LogicalTypeId::UINTEGER) {
                    out_val = static_cast<int64_t>(v.GetValue<uint64_t>());
                    return true;
                }
                if (vid == LogicalTypeId::UBIGINT) {
                    const uint64_t uv = v.GetValue<uint64_t>();
                    if (uv <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        out_val = static_cast<int64_t>(uv);
                        return true;
                    }
                }
                return false;
            }
            if (c->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
                c->return_type.IsIntegral()) {
                c = c->Cast<BoundCastExpression>().child.get();
                continue;
            }
            break;
        }
        return false;
    };

    auto temporal_extract_upper = [](const std::string &unit) -> uint64_t {
        if (unit == "quarter" || unit == "quarters") return 5ULL;
        if (unit == "month" || unit == "months") return 13ULL;
        if (unit == "day" || unit == "days" || unit == "dayofmonth") return 32ULL;
        if (unit == "hour" || unit == "hours") return 25ULL;
        if (unit == "minute" || unit == "minutes" || unit == "second" || unit == "seconds") {
            return 61ULL;
        }
        if (unit == "dow" || unit == "dayofweek" || unit == "isodow") return 8ULL;
        if (unit == "week" || unit == "weeks") return 55ULL;
        if (unit == "doy" || unit == "dayofyear") return 367ULL;
        return 0ULL;
    };

    auto infer_static_expr_upper = [&](const Expression *e) -> uint64_t {
        uint64_t best = 0ULL;
        auto upd = [&](uint64_t u) {
            if (u > 0ULL && (best == 0ULL || u < best)) {
                best = u;
            }
        };
        for (int depth = 0; depth < 8 && e != nullptr; ++depth) {
            const LogicalTypeId rtid = e->return_type.id();
            if (rtid == LogicalTypeId::BOOLEAN) upd(3ULL);
            else if (rtid == LogicalTypeId::TINYINT || rtid == LogicalTypeId::UTINYINT) {
                upd(257ULL);
            } else if (rtid == LogicalTypeId::SMALLINT || rtid == LogicalTypeId::USMALLINT) {
                upd(65537ULL);
            }
            const ExpressionClass ec = e->GetExpressionClass();
            if (ec == ExpressionClass::BOUND_CONSTANT) {
                upd(1ULL);
                break;
            }
            if (ec == ExpressionClass::BOUND_CASE) {
                const BoundCaseExpression *cur_case = &e->Cast<BoundCaseExpression>();
                uint64_t total_branches = 0ULL;
                bool all_const_out = true;
                for (int cdepth = 0; cdepth < 64 && cur_case != nullptr; ++cdepth) {
                    for (size_t ci = 0u; ci < cur_case->case_checks.size(); ++ci) {
                        if (!cur_case->case_checks[ci].then_expr ||
                            !is_const_branch(cur_case->case_checks[ci].then_expr.get())) {
                            all_const_out = false;
                            break;
                        }
                    }
                    if (!all_const_out) {
                        break;
                    }
                    total_branches += static_cast<uint64_t>(cur_case->case_checks.size());
                    if (!cur_case->else_expr || is_const_branch(cur_case->else_expr.get())) {
                        break;
                    }
                    if (cur_case->else_expr->GetExpressionClass() == ExpressionClass::BOUND_CASE) {
                        cur_case = &cur_case->else_expr->Cast<BoundCaseExpression>();
                    } else {
                        all_const_out = false;
                        break;
                    }
                }
                if (all_const_out) {
                    upd(total_branches + 2ULL);
                }
                break;
            }
            if (ec == ExpressionClass::BOUND_FUNCTION) {
                const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
                const std::string lname = StringUtil::Lower(fn.function.name);
                if (lname == "__internal_compress_integral_utinyint") {
                    upd(257ULL);
                } else if (lname == "__internal_compress_integral_usmallint") {
                    upd(65537ULL);
                } else if (fn.children.size() == 1u && fn.children[0]) {
                    upd(temporal_extract_upper(lname));
                } else if ((lname == "date_part" || lname == "extract" || lname == "datepart") &&
                           fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                           fn.children[0]->GetExpressionClass() ==
                               ExpressionClass::BOUND_CONSTANT) {
                    const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                    if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                        upd(temporal_extract_upper(StringUtil::Lower(StringValue::Get(uv))));
                    }
                } else if ((lname == "%" || lname == "mod") && fn.children.size() == 2u &&
                           fn.children[0] && fn.children[1] && fn.return_type.IsIntegral()) {
                    int64_t kv = 0LL;
                    if (try_get_small_int_const(fn.children[1].get(), kv) && kv != 0LL) {
                        const uint64_t ak =
                            (kv < 0LL) ? static_cast<uint64_t>(-(kv + 1LL)) + 1ULL
                                       : static_cast<uint64_t>(kv);
                        if (ak <= 65536ULL) {
                            const LogicalTypeId lhs_id = fn.children[0]->return_type.id();
                            const bool is_u = (lhs_id == LogicalTypeId::UTINYINT ||
                                               lhs_id == LogicalTypeId::USMALLINT ||
                                               lhs_id == LogicalTypeId::UINTEGER ||
                                               lhs_id == LogicalTypeId::UBIGINT);
                            upd(is_u ? (ak + 1ULL) : (2ULL * ak));
                        }
                    }
                } else if ((lname == "&" || lname == "bit_and") && fn.children.size() == 2u &&
                           fn.children[0] && fn.children[1] && fn.return_type.IsIntegral()) {
                    int64_t kv = -1LL;
                    bool got_k = try_get_small_int_const(fn.children[1].get(), kv);
                    if (!got_k || kv < 0LL || kv > 65535LL) {
                        got_k = try_get_small_int_const(fn.children[0].get(), kv);
                    }
                    if (got_k && kv >= 0LL && kv <= 65535LL) {
                        uint32_t m = static_cast<uint32_t>(kv);
                        uint32_t pc = 0u;
                        while (m != 0u) {
                            pc += (m & 1u);
                            m >>= 1u;
                        }
                        upd((1ULL << pc) + 1ULL);
                    }
                }
                break;
            }
            if (ec == ExpressionClass::BOUND_CAST) {
                e = e->Cast<BoundCastExpression>().child.get();
                continue;
            }
            break;
        }
        return best;
    };

    auto peel_ndv_wrapper = [](const Expression *e, uint64_t &compress_cap_out,
                               uint64_t &trunc_div_out) -> const Expression * {
        while (e != nullptr && e->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
            const std::string lname = StringUtil::Lower(fn.function.name);
            if ((lname == "__internal_compress_integral_utinyint" ||
                 lname == "__internal_compress_integral_usmallint" ||
                 lname == "__internal_compress_integral_uinteger" ||
                 lname == "__internal_compress_integral_ubigint") &&
                fn.children.size() == 2u && fn.children[0]) {
                if (lname == "__internal_compress_integral_utinyint") {
                    compress_cap_out = (compress_cap_out == 0ULL)
                                           ? 257ULL
                                           : std::min<uint64_t>(compress_cap_out, 257ULL);
                } else if (lname == "__internal_compress_integral_usmallint") {
                    compress_cap_out = (compress_cap_out == 0ULL)
                                           ? 65537ULL
                                           : std::min<uint64_t>(compress_cap_out, 65537ULL);
                }
                e = fn.children[0].get();
                continue;
            }
            if ((lname == "date_trunc" || lname == "datetrunc") && fn.children.size() == 2u &&
                fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                    const std::string unit = StringUtil::Lower(StringValue::Get(uv));
                    const LogicalTypeId tid = fn.children[1]->return_type.id();
                    uint64_t div_u = 0ULL;
                    if (tid == LogicalTypeId::TIMESTAMP || tid == LogicalTypeId::TIMESTAMP_TZ) {
                        if (unit == "second" || unit == "seconds" || unit == "s") {
                            div_u = 1000000ULL;
                        } else if (unit == "minute" || unit == "minutes" || unit == "min") {
                            div_u = 60000000ULL;
                        } else if (unit == "hour" || unit == "hours" || unit == "h") {
                            div_u = 3600000000ULL;
                        } else if (unit == "day" || unit == "days" || unit == "d") {
                            div_u = 86400000000ULL;
                        } else if (unit == "week" || unit == "weeks") {
                            div_u = 604800000000ULL;
                        } else if (unit == "month" || unit == "months") {
                            div_u = 2419200000000ULL;
                        } else if (unit == "year" || unit == "years") {
                            div_u = 31536000000000ULL;
                        }
                    } else if (tid == LogicalTypeId::DATE) {
                        if (unit == "day" || unit == "days" || unit == "d") {
                            div_u = 1ULL;
                        } else if (unit == "week" || unit == "weeks") {
                            div_u = 7ULL;
                        } else if (unit == "month" || unit == "months") {
                            div_u = 28ULL;
                        } else if (unit == "year" || unit == "years") {
                            div_u = 365ULL;
                        }
                    }
                    if (div_u > 0ULL) {
                        trunc_div_out = std::max<uint64_t>(trunc_div_out, div_u);
                        e = fn.children[1].get();
                        continue;
                    }
                }
            }
            break;
        }
        return e;
    };

    auto estimate_single_key = [&](const Expression *orig_key, uint64_t &zm_est_out,
                                   uint64_t &strict_upper_out) {
        zm_est_out = 0ULL;
        strict_upper_out = 0ULL;
        auto apply_upper = [&](uint64_t u) {
            if (u > 0ULL) {
                strict_upper_out =
                    (strict_upper_out == 0ULL) ? u : std::min<uint64_t>(strict_upper_out, u);
            }
        };
        apply_upper(infer_static_expr_upper(orig_key));
        uint64_t compress_cap = 0ULL;
        uint64_t trunc_div = 0ULL;
        const Expression *key_expr = peel_ndv_wrapper(orig_key, compress_cap, trunc_div);
        for (size_t p = 0u; p < proj_chain.size() && key_expr != nullptr; ++p) {
            const ExecNode *pn = proj_chain[p];
            const Expression *next_e = nullptr;
            if (key_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = key_expr->Cast<BoundColumnRefExpression>();
                for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size();
                     ++i) {
                    if (pn->output_bindings[i] == cr.binding) {
                        next_e = pn->expressions[i].get();
                        break;
                    }
                }
            } else if (key_expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = key_expr->Cast<BoundReferenceExpression>();
                if (br.index < pn->expressions.size()) {
                    next_e = pn->expressions[br.index].get();
                }
            } else {
                break;
            }
            apply_upper(infer_static_expr_upper(next_e));
            key_expr = peel_ndv_wrapper(next_e, compress_cap, trunc_div);
        }
        apply_upper(compress_cap);
        apply_upper(infer_static_expr_upper(key_expr));

        if (!tz || !cur || !key_expr ||
            (key_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF &&
             key_expr->GetExpressionClass() != ExpressionClass::BOUND_REF)) {
            return;
        }
        const bool pushdown_proj = cur->table_function.projection_pushdown;
        const bool use_proj = (pushdown_proj && !cur->projection_ids.empty());
        uint32_t cidx = std::numeric_limits<uint32_t>::max();
        if (key_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = key_expr->Cast<BoundColumnRefExpression>();
            for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
                if (cur->output_bindings[i] == cr.binding) {
                    const idx_t rel = use_proj ? cur->projection_ids[i] : i;
                    if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                        cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                    }
                    break;
                }
            }
        } else {
            const BoundReferenceExpression &br = key_expr->Cast<BoundReferenceExpression>();
            const idx_t idx = br.index;
            const bool ok =
                use_proj ? (idx < cur->projection_ids.size()) : (idx < cur->column_ids.size());
            if (ok) {
                const idx_t rel = use_proj ? cur->projection_ids[idx] : idx;
                if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                    cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                }
            }
        }
        if (cidx >= tz->num_cols()) {
            return;
        }
        uint64_t max_rg_ndv = 0ULL;
        uint64_t sum_rg_ndv = 0ULL;
        bool all_have_mm = true;
        int64_t gmin = std::numeric_limits<int64_t>::max();
        int64_t gmax = std::numeric_limits<int64_t>::min();
        const uint32_t nrgs = tz->rg_count();
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbRgZoneMap &zm = tz->chunk(cidx, rg).zone_map;
            if (zm.distinct_count > max_rg_ndv) {
                max_rg_ndv = zm.distinct_count;
            }
            if (sum_rg_ndv <= input_row_count - zm.distinct_count) {
                sum_rg_ndv += zm.distinct_count;
            } else {
                sum_rg_ndv = input_row_count;
            }
            if (zm.has_min_max != 0u && zm.is_floating == 0u && zm.is_unsigned == 0u) {
                if (zm.min_i64 < gmin) gmin = zm.min_i64;
                if (zm.max_i64 > gmax) gmax = zm.max_i64;
            } else {
                all_have_mm = false;
            }
        }
        if (max_rg_ndv > 0ULL) {
            uint64_t zm_est = sum_rg_ndv;
            if (has_intervening_filter && tz->total_rows() > 0ULL) {
                const double sel = static_cast<double>(input_row_count) /
                                   static_cast<double>(tz->total_rows());
                const uint64_t scaled = static_cast<uint64_t>(
                    static_cast<double>(sum_rg_ndv) * std::min(1.0, sel));
                zm_est = std::max<uint64_t>(64ULL, scaled);
            } else if (sum_rg_ndv > max_rg_ndv * 8ULL && est > max_rg_ndv) {
                zm_est = std::max<uint64_t>(est, max_rg_ndv * 2ULL);
            }
            zm_est_out = std::min<uint64_t>(input_row_count, zm_est);
        }
        if (all_have_mm && gmin <= gmax) {
            const uint64_t span = static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin);
            if (trunc_div > 0ULL) {
                const uint64_t buckets = (span / trunc_div) + 3ULL;
                apply_upper(buckets);
            } else if (span < std::numeric_limits<uint64_t>::max() - 2ULL) {
                apply_upper(span + 2ULL); // +1 inclusive, +1 for NULL
            }
        }
    };

    uint64_t max_zm = 0ULL;
    uint64_t prod_upper = 1ULL;
    bool all_have_upper = !key_exprs.empty();
    bool upper_overflow = false;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        if (!key_exprs[k]) {
            all_have_upper = false;
            continue;
        }
        uint64_t zm_k = 0ULL;
        uint64_t up_k = 0ULL;
        estimate_single_key(key_exprs[k], zm_k, up_k);
        if (zm_k > max_zm) {
            max_zm = zm_k;
        }
        if (up_k == 0ULL) {
            all_have_upper = false;
        } else if (!upper_overflow) {
            if (prod_upper > std::numeric_limits<uint64_t>::max() / up_k) {
                upper_overflow = true;
            } else {
                prod_upper *= up_k;
            }
        }
    }
    if (max_zm > 0ULL) {
        est = std::max<uint64_t>(est, std::min<uint64_t>(input_row_count, max_zm));
    }
    if (all_have_upper && !upper_overflow && prod_upper > 0ULL &&
        (est == 0ULL || prod_upper < est)) {
        est = std::min<uint64_t>(input_row_count, prod_upper);
    }
    return est;
}

} // namespace ops_detail

uint64_t EstimateGroupedAggNdv(ExecRuntimeState &state, const ExecNode &agg_node,
                               uint64_t input_row_count) {
    if (agg_node.groups.empty() || input_row_count == 0ULL) {
        return 1ULL;
    }
    std::vector<const Expression *> key_exprs;
    key_exprs.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        key_exprs.push_back(agg_node.groups[k].get());
    }
    const ExecNode *child =
        (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    const uint64_t opt_hint =
        (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL)
            ? agg_node.estimated_cardinality
            : 0ULL;
    return EstimateKeyExprsNdv(state, child, key_exprs, input_row_count, opt_hint);
}

} // namespace tenzza
} // namespace duckdb
