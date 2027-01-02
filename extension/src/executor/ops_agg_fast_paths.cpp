// SPDX-License-Identifier: Apache-2.0
// Fast-path ungrouped COUNT(*) (TZDB metadata & filtered store + S1 LocalDict count_pred),
// S1 VARCHAR filter extraction, and metadata/domain-backed NDV estimation (ZT-05).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/scan_source.hpp"
#include "abi/string_expr_loader.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_rg_tristate_prune.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

DeviceTable MakeCountStarHostTable(ExecRuntimeState &state, const ExecNode &node, uint64_t matched,
                                   const char *variant_id = "agg.a0_tree_rle") {
    state.RecordVariant(variant_id, "ungrouped_fixed_aggregate");
    auto one_row = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch; ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types); ch.SetCardinality(1u);
    const Value v = Value::BIGINT(static_cast<int64_t>(matched));
    for (size_t a = 0u; a < node.expressions.size(); ++a) ch.SetValue(a, 0u, v);
    one_row->Append(ch); return MakeHostBackedTable(state, one_row, node.output_bindings);
}

#ifdef TENZZA_PACKED_VARCHAR_130
inline bool IsDirectRef0(const Expression &e) {
    return e.GetExpressionClass() == ExpressionClass::BOUND_REF && e.Cast<BoundReferenceExpression>().index == 0;
}
inline bool IsConstEmptyVarchar(const Expression &e) {
    if (e.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = e.Cast<BoundConstantExpression>().value;
    return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty();
}
#endif

} // namespace

namespace ops_detail {

bool ExecuteTzdbMetadataCountStar(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &node.phys_plan) || !ast_analysis::IsAllCountStarAggNode(node, true) ||
        (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle")) return false;
    const ExecNode &scan_node = *node.children[0];
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.expressions.empty()) return false;
    std::shared_ptr<TzdbTableHandle> tz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
    if (!tz) return false;

    uint64_t matched = 0ULL;
    uint32_t pruned_rgs = tz->rg_count();
    if (!scan_node.table_filters || scan_node.table_filters->filters.empty()) {
        matched = tz->total_rows();
    } else if (scan_node.table_filters->filters.size() == 1u) {
#ifdef TENZZA_PACKED_VARCHAR_130
        const auto &tf_entry = *scan_node.table_filters->filters.begin();
        if (tf_entry.first >= scan_node.column_ids.size() ||
            scan_node.column_ids[tf_entry.first].IsVirtualColumn()) {
            return false;
        }
        int32_t pred_op = 0;
        int64_t cmp_val = 0LL;
        if (!TenzzaExtractSingleIntFilter(*tf_entry.second, pred_op, cmp_val)) return false;
        RgPredOp rg_op = RG_PRED_UNKNOWN_KEEP;
        if (pred_op == TENZZA_PRED_NE) rg_op = RG_PRED_NE;
        else if (pred_op == TENZZA_PRED_EQ) rg_op = RG_PRED_EQ;
        else if (pred_op == TENZZA_PRED_GT) rg_op = RG_PRED_GT;
        else if (pred_op == TENZZA_PRED_LT) rg_op = RG_PRED_LT;
        const idx_t col_idx = scan_node.column_ids[tf_entry.first].GetPrimaryIndex();
        if (rg_op == RG_PRED_UNKNOWN_KEEP || col_idx >= tz->num_cols() ||
            !RowGroupPruner::ComputeFilteredCountTzdb(*tz, col_idx, tz->duckdb_types()[col_idx],
                                                      rg_op, cmp_val, matched, pruned_rgs)) {
            return false;
        }
#else
        return false;
#endif
    } else {
        return false;
    }

    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs)); SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    out_table = MakeCountStarHostTable(state, node, matched); return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool ExtractSingleVarcharS1Filter(const StoreScanSource &src, const ExecNode &scan_node,
                                     const ExecNode *mid_filter_or_null,
                                     const std::vector<StoreColSpec> &scan_out_specs,
                                     const StoreColSpec *required_col_or_null, bool allow_order_ops,
                                     SingleVarcharS1FilterInfo &out) {
    out = SingleVarcharS1FilterInfo();
    if (required_col_or_null) {
        if (!required_col_or_null->is_varchar || required_col_or_null->is_row_id) return false;
        out.has_col = true;
        out.col_spec = *required_col_or_null;
    }

    std::vector<StoreColSpec> filter_specs; vector<ColumnBinding> filter_bindings;
    vector<unique_ptr<Expression>> all_preds; std::vector<uint8_t> filter_slot_used;
    if (!scan_source_detail::CollectStoreScanFilterSpecsAndPredsCore(
            src, scan_node, mid_filter_or_null, scan_out_specs, filter_specs, filter_bindings,
            all_preds, filter_slot_used)) return false;
    if (all_preds.empty()) {
        if (!out.has_col) return false;
        CheckNonBinaryCollationInTypeOrThrow(out.col_spec.logical_type);
        return (required_col_or_null != nullptr);
    }

    std::unordered_set<uint64_t> allowed_binds;
    for (size_t i = 0u; i < filter_specs.size() && i < filter_slot_used.size(); ++i) {
        if (filter_slot_used[i] == 0u) continue;
        const StoreColSpec &sp = filter_specs[i];
        if (!sp.is_varchar || sp.is_row_id) return false;
        if (!out.has_col) { out.has_col = true; out.col_spec = sp; }
        else if (out.col_spec.cidx != sp.cidx) return false;
        if (i < filter_bindings.size()) allowed_binds.insert(ast_analysis::PackBindingKey(filter_bindings[i]));
    }
    if (!out.has_col) return false;
    CheckNonBinaryCollationInTypeOrThrow(out.col_spec.logical_type);

    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < all_preds.size(); ++i) if (all_preds[i]) ast_analysis::FlattenConjunctionAnd(*all_preds[i], flat);

    bool saw_is_not_null = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        unique_ptr<Expression> cp = flat[i]->Copy();
        if (!ast_analysis::RewriteColRefToRef0(cp, allowed_binds, filter_slot_used, out.col_spec.logical_type)) return false;
        const Expression *e = cp.get();
        if (!e || e->IsVolatile() || e->HasSubquery() || ExprContainsErrorFunction(*e)) return false;
        CheckNonBinaryCollationOrThrow(*e);

        if (e->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR &&
            e->GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) {
            const auto &op = e->Cast<BoundOperatorExpression>();
            if (op.children.size() == 1u && op.children[0] && IsDirectRef0(*op.children[0])) {
                saw_is_not_null = true;
                continue;
            }
            return false;
        }
        if (e->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON &&
            e->GetExpressionType() == ExpressionType::COMPARE_NOTEQUAL) {
            const auto &cmp = e->Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right &&
                ((IsDirectRef0(*cmp.left) && IsConstEmptyVarchar(*cmp.right)) ||
                 (IsDirectRef0(*cmp.right) && IsConstEmptyVarchar(*cmp.left)))) {
                out.has_neq_empty = true;
                continue;
            }
        }
        if (out.has_s1_pred) return false;

        ExprLoweringOptions opts; opts.site = ExprLoweringSite::WHERE_FILTER; opts.is_compressed_storage = true;
        opts.external_input_types.push_back(out.col_spec.logical_type);
        LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*e, opts);
        if (!lowered.ok) {
            if (lowered.fail_code == static_cast<int32_t>(TENZZA_EXPR_ERR_NON_BINARY_COLLATION))
                MapExprEngineStatusToDuckDBException(lowered.fail_code, "s1_local_dict_filter");
            return false;
        }
        if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
            lowered.program.num_instructions != 1u || lowered.program.instructions[0].opcode != TENZZA_EOP_STRING_PRED_REF) return false;
        const LoweredStringOp &sop = lowered.string_ops[0];
        const bool is_basic = (sop.op_kind == TENZZA_STR_OP_EQ || sop.op_kind == TENZZA_STR_OP_NEQ ||
            sop.op_kind == TENZZA_STR_OP_CONTAINS || sop.op_kind == TENZZA_STR_OP_PREFIX ||
            sop.op_kind == TENZZA_STR_OP_SUFFIX || sop.op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT);
        const bool is_ord = (sop.op_kind == TENZZA_STR_OP_LT || sop.op_kind == TENZZA_STR_OP_LE ||
            sop.op_kind == TENZZA_STR_OP_GT || sop.op_kind == TENZZA_STR_OP_GE);
        if (!is_basic && !(allow_order_ops && is_ord)) return false;
        out.has_s1_pred = true; out.s1_op = sop;
    }
    return !(saw_is_not_null && !out.has_neq_empty && !out.has_s1_pred);
}

bool ExecuteStoreFilteredCountStar(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &node.phys_plan) || !ast_analysis::IsAllCountStarAggNode(node, false) ||
        (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle")) return false;

    std::vector<const ExecNode *> dummy_projs;
    const ExecNode *cur = nullptr;
    agg_sink_detail::PeelProjectionsBelow(node, 4u, dummy_projs, cur);
    const ExecNode *mid_filter = nullptr, *scan_node = nullptr;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN) scan_node = cur;
    else if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
             cur->children[0] && cur->children[0]->kind == ExecNodeKind::SEQ_SCAN) {
        mid_filter = cur; scan_node = cur->children[0].get();
    } else return false;

    StoreScanSource src; std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveStoreScanSource(state, *scan_node, src) || !ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) return false;

    // 1. Zero-copy S1 LocalDict predicate-count fast path.
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    SingleVarcharS1FilterInfo finfo;
    if (s1_api.HasCountPred() &&
        ExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, nullptr, true, finfo) &&
        finfo.has_col && (finfo.has_s1_pred != finfo.has_neq_empty)) {
        std::unordered_map<uint32_t, DeviceColumn> s1_refs;
        std::vector<StoreColSpec> one_spec(1u, finfo.col_spec);
        if (EnsureStoreBaseColumnRefs(state, src, one_spec, s1_refs)) {
            auto rit = s1_refs.find(finfo.col_spec.cidx);
            if (rit != s1_refs.end() && rit->second.IsDirectStoreRef() &&
                rit->second.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
                TenzzaColumnView str_view = rit->second.MakeView();
                LoweredStringOp eff_op;
                if (finfo.has_s1_pred) {
                    eff_op = finfo.s1_op;
                } else {
                    eff_op.op_kind = TENZZA_STR_OP_NEQ;
                    eff_op.has_like_desc = true;
                    eff_op.like_desc.anchored_start = eff_op.like_desc.anchored_end =
                        eff_op.like_desc.negated = 1u;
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
                    out_table = MakeCountStarHostTable(state, node, fast_count);
                    return true;
                }
                if (s1_rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
                    MapStringEngineStatusToDuckDBException(s1_rc, "s1_local_dict_count_pred");
                }
            }
        }
    }

    if (!GetNativeAnalyticalApi().HasGroupedAgg()) return false;
    std::unordered_map<uint32_t, DeviceColumn> resident_refs; bool has_sel = false;
    DeviceBuffer d_surv, direct_bitmask; uint64_t surviving = src.total_rows; DeviceColumn pred_col;
    if (!EvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs, resident_refs,
                                         has_sel, d_surv, surviving, &pred_col, true, false, false, &direct_bitmask, nullptr)) return false;
    uint64_t matched = src.total_rows;
    if (has_sel) {
        if (!direct_bitmask.Empty()) { if (!CountBitmaskSetBitsOnGpu(state, direct_bitmask, src.total_rows, matched)) return false; }
        else if (pred_col.row_count == 0ULL) matched = surviving;
        else if (!CountBoolTrueOnGpu(state, pred_col, matched)) return false;
    }
    out_table = MakeCountStarHostTable(state, node, matched); return true;
}
#endif

uint64_t EstimateKeyExprsNdv(ExecRuntimeState &state, const ExecNode *child_node,
                             const std::vector<const Expression *> &key_exprs,
                             uint64_t input_row_count, uint64_t opt_card_hint,
                             uint64_t *exact_upper_bound_out) {
    return ast_analysis::EstimateKeyExprsNdvAst(state.exec_ctx.client, child_node, key_exprs,
                                                input_row_count, opt_card_hint,
                                                exact_upper_bound_out);
}

uint64_t EstimateKeyExprsExactDomainUpperBound(ExecRuntimeState &state, const ExecNode *child_node,
                                               const std::vector<const Expression *> &key_exprs,
                                               uint64_t input_row_count) {
    return ast_analysis::EstimateKeyExprsExactDomainUpperBoundAst(
        state.exec_ctx.client, child_node, key_exprs, input_row_count);
}

bool ExecuteVerifiedBitmaskDistinctAgg(ExecRuntimeState &state, const DeviceTable &wt, const std::vector<TenzzaAggKeySpec> &ks, const std::vector<TenzzaAggSpec> &as, const std::vector<LogicalType> &okt, const std::vector<LogicalType> &oat, const std::vector<TenzzaDType> &oad, const std::vector<TenzzaBitmaskDistinctHint> &hints, uint64_t ndv, std::vector<DeviceColumn> &okc, std::vector<DeviceColumn> &oac, TenzzaAggResultDesc &res) {
    std::vector<DeviceColumn> mh; std::vector<uint8_t> enc; std::vector<const DeviceColumn *> ec; std::vector<TenzzaColumnView> wv;
    agg_sink_detail::PrepareWorkTableViews(state, wt, as, nullptr, true, false, false, mh, enc, ec, wv);
    if (!DispatchBitmaskDistinctAbi(wv, wt.row_count, wt.has_filter_bitmask ? wt.filter_bitmask.As<uint64_t>() : nullptr, ks, as, okt, oat, oad, hints, ndv, state.device_id, okc, oac, res)) return false;
    if (ks.empty()) {
        const bool t1 = agg_sink_detail::IsAggTier1Base(state, state.active_node_plan);
        state.RecordVariant(t1 ? "agg.a4_global_hash" : "agg.a0_tree_rle",
                            t1 ? "grouped_aggregate_scan" : "ungrouped_fixed_aggregate");
    } else {
        agg_sink_detail::RecordExecutedAggVariantCode(state, res.executed_variant);
    }
    state.RecordKernelLaunch(1ULL); return true;
}

} // namespace ops_detail

uint64_t EstimateGroupedAggNdv(ExecRuntimeState &state, const ExecNode &agg_node,
                               uint64_t input_row_count) {
    if (agg_node.groups.empty() || input_row_count == 0ULL) return 1ULL;
    std::vector<const Expression *> key_exprs; key_exprs.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) key_exprs.push_back(agg_node.groups[k].get());
    const ExecNode *child = (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    // SC-19b: strictly domain/storage-metadata bounds + measured input_row_count (zero static cardinality).
    uint64_t est = ops_detail::EstimateKeyExprsNdv(state, child, key_exprs, input_row_count, 0ULL);
    if (agg_node.groups.size() == 1u && agg_node.groups[0]) {
        TenzzaDType kdt = TENZZA_DTYPE_I64; int64_t kmn = 0LL, kmx = 0LL; bool ksgn = true;
        if (TryMapLogicalTypeToBridgeDType(agg_node.groups[0]->return_type, kdt) &&
            TryExtractVerifiedColMinMaxMetadata(state.exec_ctx.client, agg_node, *agg_node.groups[0], kdt, agg_node.groups[0]->return_type, kmn, kmx, ksgn)) {
            const uint64_t sp = ksgn ? (kmx >= kmn ? static_cast<uint64_t>(kmx) - static_cast<uint64_t>(kmn) : UINT64_MAX) : (static_cast<uint64_t>(kmx) >= static_cast<uint64_t>(kmn) ? static_cast<uint64_t>(kmx) - static_cast<uint64_t>(kmn) : UINT64_MAX);
            if (sp <= UINT64_MAX - 2ULL) { const uint64_t ub = std::min<uint64_t>(input_row_count, sp + 2ULL); if (ub > 0ULL && (est == 0ULL || ub < est)) est = ub; }
        }
    }
    return est;
}

} // namespace tenzza
} // namespace duckdb
