// SPDX-License-Identifier: Apache-2.0
// Fast-path ungrouped COUNT(*) (TZDB metadata & filtered store + S1 LocalDict count_pred),
// S1 VARCHAR filter extraction, and PhysicalNodePlan-backed NDV estimation (Slice S-4D).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/scan_source.hpp"
#include "abi/string_expr_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "executor/expr_eval_ext.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/packed_varchar_reader.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"

#include <algorithm>
#include <cmath>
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

bool IsAllCountStarAggNode(const ExecNode &node, bool require_single_expr) {
    if (!node.groups.empty() || node.children.size() != 1u || !node.children[0] ||
        node.expressions.empty() || (require_single_expr && node.expressions.size() != 1u)) {
        return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string cname = CanonicalFuncName(agg);
        if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
            !(cname == "count_star" || (cname == "count" && agg.children.empty())) ||
            agg.return_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
    }
    return true;
}

DeviceTable MakeCountStarHostTable(ExecRuntimeState &state, const ExecNode &node, uint64_t matched,
                                   const char *variant_id = "agg.a0_tree_rle") {
    state.RecordVariant(variant_id, "ungrouped_fixed_aggregate");
    auto one_row = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types);
    DataChunk ch; ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types); ch.SetCardinality(1u);
    const Value v = Value::BIGINT(static_cast<int64_t>(matched));
    for (size_t a = 0u; a < node.expressions.size(); ++a) ch.SetValue(a, 0u, v);
    one_row->Append(ch); return MakeHostBackedTable(state, one_row, node.output_bindings);
}

std::shared_ptr<TzdbTableHandle> ResolveTzdbHandleForScan(ClientContext &client,
                                                          const ExecNode &scan_node) {
    if (!scan_node.bind_data) return nullptr;
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (!tz && IsTableFunctionName(scan_node.table_function, "seq_scan")) {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            if (TenzzaIsReadOnlyCheckpointedTable(client, dt)) {
                tz = TzdbRegistry::Instance().FindForDuckTable(client, dt);
            }
        }
    }
    return tz;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool RewriteColRefToRef0InPlace(unique_ptr<Expression> &expr_ptr,
                                const std::unordered_set<uint64_t> &allowed_bindings,
                                const std::vector<uint8_t> &allowed_ref_slots,
                                const LogicalType &col_type) {
    if (!expr_ptr) return true;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 ||
            allowed_bindings.find(PackBindingKey(cr.binding)) == allowed_bindings.end()) {
            return false;
        }
        expr_ptr = make_uniq<BoundReferenceExpression>(col_type, 0);
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= allowed_ref_slots.size() || allowed_ref_slots[br.index] == 0u) return false;
        expr_ptr = make_uniq<BoundReferenceExpression>(col_type, 0);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &ch) {
        if (ok && !RewriteColRefToRef0InPlace(ch, allowed_bindings, allowed_ref_slots, col_type)) ok = false;
    });
    return ok;
}

inline bool IsDirectRef0(const Expression &e) {
    return e.GetExpressionClass() == ExpressionClass::BOUND_REF &&
           e.Cast<BoundReferenceExpression>().index == 0;
}

inline bool IsConstEmptyVarchar(const Expression &e) {
    if (e.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &v = e.Cast<BoundConstantExpression>().value;
    return !v.IsNull() && v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty();
}
#endif

uint64_t TemporalExtractUpper(const std::string &u) {
    if (u == "dow" || u == "dayofweek" || u == "isodow") return 8ULL;
    if (u == "quarter" || u == "quarters") return 5ULL;
    if (u == "month" || u == "mon" || u == "months" || u == "mons") return 13ULL;
    if (u == "hour" || u == "hr" || u == "hours" || u == "hrs") return 25ULL;
    if (u == "day" || u == "dayofmonth" || u == "days") return 32ULL;
    if (u == "week" || u == "weeks") return 55ULL;
    if (u == "minute" || u == "min" || u == "minutes" || u == "mins" ||
        u == "second" || u == "sec" || u == "seconds" || u == "secs") return 61ULL;
    if (u == "doy" || u == "dayofyear") return 367ULL;
    return 0ULL;
}

uint64_t InferStaticExprNdvUpper(const Expression *e) {
    uint64_t best = 0ULL;
    auto upd = [&](uint64_t u) { if (u > 0ULL && (best == 0ULL || u < best)) best = u; };
    for (int depth = 0; depth < 8 && e != nullptr; ++depth) {
        const LogicalTypeId rtid = e->return_type.id();
        if (rtid == LogicalTypeId::BOOLEAN) upd(3ULL);
        else if (rtid == LogicalTypeId::TINYINT || rtid == LogicalTypeId::UTINYINT) upd(257ULL);
        else if (rtid == LogicalTypeId::SMALLINT || rtid == LogicalTypeId::USMALLINT) upd(65537ULL);
        const ExpressionClass ec = e->GetExpressionClass();
        if (ec == ExpressionClass::BOUND_CONSTANT) { upd(1ULL); break; }
        if (ec == ExpressionClass::BOUND_CAST) { e = e->Cast<BoundCastExpression>().child.get(); continue; }
        if (ec == ExpressionClass::BOUND_FUNCTION) {
            const BoundFunctionExpression &fn = e->Cast<BoundFunctionExpression>();
            const std::string cname = CanonicalFuncName(fn);
            if (cname == "__internal_compress_integral_utinyint") upd(257ULL);
            else if (cname == "__internal_compress_integral_usmallint") upd(65537ULL);
            else if (fn.children.size() == 1u && fn.children[0]) upd(TemporalExtractUpper(cname));
            else if ((cname == "date_part" || cname == "extract") && fn.children.size() == 2u &&
                     fn.children[0] &&
                     fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                    upd(TemporalExtractUpper(StringUtil::Lower(StringValue::Get(uv))));
                }
            }
            break;
        }
        break;
    }
    return best;
}

} // namespace

namespace ops_detail {

bool TryTzdbMetadataCountStar(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &node.phys_plan) || !IsAllCountStarAggNode(node, true) ||
        (!state.forced_variant.empty() && state.forced_variant != "agg.a0_tree_rle")) return false;
    const ExecNode &scan_node = *node.children[0];
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.expressions.empty()) return false;
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
    if (!tz) return false;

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
    } else {
        return false;
    }

    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs)); SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    out_table = MakeCountStarHostTable(state, node, matched); return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExtractSingleVarcharS1Filter(const StoreScanSource &src, const ExecNode &scan_node,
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
        if (i < filter_bindings.size()) allowed_binds.insert(PackBindingKey(filter_bindings[i]));
    }
    if (!out.has_col) return false;
    CheckNonBinaryCollationInTypeOrThrow(out.col_spec.logical_type);

    std::vector<const Expression *> flat;
    for (size_t i = 0u; i < all_preds.size(); ++i) {
        if (all_preds[i]) FlattenAndExprsForPrune(*all_preds[i], flat);
    }

    bool saw_is_not_null = false;
    for (size_t i = 0u; i < flat.size(); ++i) {
        unique_ptr<Expression> cp = flat[i]->Copy();
        if (!RewriteColRefToRef0InPlace(cp, allowed_binds, filter_slot_used,
                                        out.col_spec.logical_type)) {
            return false;
        }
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

bool TryStoreFilteredCountStar(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &node.phys_plan) || !IsAllCountStarAggNode(node, false) ||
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
    if (!TryResolveStoreScanSource(state, *scan_node, src) || !ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) return false;

    // 1. Zero-copy S1 LocalDict predicate-count fast path.
    const S1LocalDictAggApi &s1_api = GetS1LocalDictAggApi();
    SingleVarcharS1FilterInfo finfo;
    if (s1_api.HasCountPred() &&
        TryExtractSingleVarcharS1Filter(src, *scan_node, mid_filter, scan_out_specs, nullptr, true, finfo) &&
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

    // 2. O(|dict|) COUNT(*) for single-column computed-VARCHAR ExpressionFilter pushed into scan.
    if (!mid_filter && scan_node->expressions.empty() && scan_node->table_filters &&
        scan_node->table_filters->filters.size() == 1u && state.forced_variant.empty()) {
        const auto &tf_kv = *scan_node->table_filters->filters.begin();
        StoreColSpec col_spec;
        if (tf_kv.second && tf_kv.second->filter_type == TableFilterType::EXPRESSION_FILTER &&
            tf_kv.first < scan_node->column_ids.size() &&
            TryResolveStoreColSpec(src, scan_node->column_ids[tf_kv.first], col_spec) &&
            !col_spec.is_row_id && col_spec.dtype == TENZZA_DTYPE_VARCHAR) {
            const ExpressionFilter &ef = tf_kv.second->Cast<ExpressionFilter>();
            if (ef.expr && !IsZeroIntermediateFusedVarcharExpr(*ef.expr) &&
                ExprHasComputedVarcharTransform(*ef.expr, false)) {
                std::unordered_map<uint32_t, DeviceColumn> d_refs;
                std::vector<StoreColSpec> one_spec(1u, col_spec);
                if (EnsureStoreBaseColumnRefs(state, src, one_spec, d_refs)) {
                    auto rit = d_refs.find(col_spec.cidx);
                    uint64_t dict_matched = 0ULL;
                    if (rit != d_refs.end() &&
                        TryCountSingleVarcharDictExprFilter(state, rit->second, *ef.expr, dict_matched)) {
                        out_table = MakeCountStarHostTable(state, node, dict_matched,
                                                           "agg.a3_compressed_preagg");
                        return true;
                    }
                }
            }
        }
    }

    if (!GetNativeAnalyticalApi().HasGroupedAgg()) return false;
    std::unordered_map<uint32_t, DeviceColumn> resident_refs; bool has_sel = false;
    DeviceBuffer d_surv, direct_bitmask; uint64_t surviving = src.total_rows; DeviceColumn pred_col;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs, resident_refs,
                                            has_sel, d_surv, surviving, &pred_col, true, false, false, &direct_bitmask)) return false;
    uint64_t matched = src.total_rows;
    if (has_sel) {
        if (!direct_bitmask.Empty()) { if (!TryCountBitmaskSetBitsOnGpu(state, direct_bitmask, src.total_rows, matched)) return false; }
        else if (pred_col.row_count == 0ULL) matched = surviving;
        else if (!TryCountBoolTrueOnGpu(state, pred_col, matched)) return false;
    }
    out_table = MakeCountStarHostTable(state, node, matched); return true;
}
#endif

uint64_t EstimateKeyExprsNdv(ExecRuntimeState &state, const ExecNode *child_node,
                             const std::vector<const Expression *> &key_exprs,
                             uint64_t input_row_count, uint64_t opt_card_hint) {
    if (key_exprs.empty() || input_row_count == 0ULL) return 1ULL;
    uint64_t est = (opt_card_hint > 0ULL) ? std::min<uint64_t>(input_row_count, opt_card_hint) : 0ULL;

    const ExecNode *cur = child_node;
    bool has_filter = false;
    std::vector<const ExecNode *> proj_chain;
    while (cur != nullptr) {
        if (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) { cur = nullptr; break; }
            if (cur->kind == ExecNodeKind::PROJECTION) proj_chain.push_back(cur);
            else has_filter = true;
            cur = cur->children[0].get();
        } else break;
    }
    std::shared_ptr<TzdbTableHandle> tz;
    if (cur && cur->kind == ExecNodeKind::SEQ_SCAN && cur->bind_data) {
        if ((cur->table_filters && !cur->table_filters->filters.empty()) || !cur->expressions.empty()) has_filter = true;
        tz = ResolveTzdbHandleForScan(state.exec_ctx.client, *cur);
        if (tz && tz->rg_count() == 0u) tz.reset();
    }

    auto peel_wrapper = [](const Expression *e, uint64_t &ccap, uint64_t &tdiv) -> const Expression * {
        while (e && e->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            const auto &fn = e->Cast<BoundFunctionExpression>();
            const std::string c = CanonicalFuncName(fn);
            if ((c == "__internal_compress_integral_utinyint" || c == "__internal_compress_integral_usmallint" ||
                 c == "__internal_compress_integral_uinteger" || c == "__internal_compress_integral_ubigint") &&
                fn.children.size() == 2u && fn.children[0]) {
                if (c == "__internal_compress_integral_utinyint") ccap = ccap ? std::min<uint64_t>(ccap, 257ULL) : 257ULL;
                else if (c == "__internal_compress_integral_usmallint") ccap = ccap ? std::min<uint64_t>(ccap, 65537ULL) : 65537ULL;
                e = fn.children[0].get(); continue;
            }
            if ((c == "date_trunc" || c == "datetrunc") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const Value &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
                if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
                    const std::string u = StringUtil::Lower(StringValue::Get(uv));
                    const LogicalTypeId tid = fn.children[1]->return_type.id();
                    uint64_t d = 0ULL;
                    static const struct { const char *a, *b, *c; uint64_t ts, dt; } kU[] = {
                        {"second","seconds","s",1000000ULL,0ULL}, {"minute","minutes","min",60000000ULL,0ULL},
                        {"hour","hours","h",3600000000ULL,0ULL}, {"day","days","d",86400000000ULL,1ULL},
                        {"week","weeks","",604800000000ULL,7ULL}, {"month","months","",2419200000000ULL,28ULL},
                        {"year","years","",31536000000000ULL,365ULL},
                    };
                    for (size_t i = 0u; i < 7u; ++i) {
                        if (u == kU[i].a || u == kU[i].b || (kU[i].c[0] && u == kU[i].c)) {
                            d = (tid == LogicalTypeId::DATE) ? kU[i].dt : ((tid == LogicalTypeId::TIMESTAMP || tid == LogicalTypeId::TIMESTAMP_TZ) ? kU[i].ts : 0ULL);
                            break;
                        }
                    }
                    if (d > 0ULL) { tdiv = std::max<uint64_t>(tdiv, d); e = fn.children[1].get(); continue; }
                }
            }
            break;
        }
        return e;
    };

    uint64_t max_zm = 0ULL, prod_upper = 1ULL;
    bool all_up = true, up_ovf = false;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        if (!key_exprs[k]) { all_up = false; continue; }
        uint64_t zm_k = 0ULL, up_k = 0ULL, ccap = 0ULL, tdiv = 0ULL;
        auto upd_u = [&](uint64_t u) { if (u > 0ULL) up_k = up_k ? std::min<uint64_t>(up_k, u) : u; };
        upd_u(InferStaticExprNdvUpper(key_exprs[k]));
        const Expression *ke = peel_wrapper(key_exprs[k], ccap, tdiv);
        for (size_t p = 0u; p < proj_chain.size() && ke != nullptr; ++p) {
            const ExecNode *pn = proj_chain[p]; const Expression *ne = nullptr;
            if (ke->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = ke->Cast<BoundColumnRefExpression>();
                for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                    if (pn->output_bindings[i] == cr.binding) { ne = pn->expressions[i].get(); break; }
                }
            } else if (ke->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t bi = ke->Cast<BoundReferenceExpression>().index;
                if (bi < pn->expressions.size()) ne = pn->expressions[bi].get();
            } else break;
            upd_u(InferStaticExprNdvUpper(ne));
            ke = peel_wrapper(ne, ccap, tdiv);
        }
        upd_u(ccap); upd_u(InferStaticExprNdvUpper(ke));

        if (tz && cur && ke &&
            (ke->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
             ke->GetExpressionClass() == ExpressionClass::BOUND_REF)) {
            const bool use_p = cur->table_function.projection_pushdown && !cur->projection_ids.empty();
            uint32_t cidx = std::numeric_limits<uint32_t>::max();
            if (ke->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const ColumnBinding b = ke->Cast<BoundColumnRefExpression>().binding;
                for (size_t i = 0u; i < cur->output_bindings.size(); ++i) {
                    if (!(cur->output_bindings[i] == b)) continue;
                    const idx_t rel = use_p ? cur->projection_ids[i] : i;
                    if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                        cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                    }
                    break;
                }
            } else {
                const idx_t idx = ke->Cast<BoundReferenceExpression>().index;
                const bool ok = use_p ? (idx < cur->projection_ids.size()) : (idx < cur->column_ids.size());
                if (ok) {
                    const idx_t rel = use_p ? cur->projection_ids[idx] : idx;
                    if (rel < cur->column_ids.size() && !cur->column_ids[rel].IsVirtualColumn()) {
                        cidx = static_cast<uint32_t>(cur->column_ids[rel].GetPrimaryIndex());
                    }
                }
            }
            if (cidx < tz->num_cols()) {
                uint64_t max_rg = 0ULL, sum_rg = 0ULL; bool all_mm = true;
                int64_t gmin = std::numeric_limits<int64_t>::max(), gmax = std::numeric_limits<int64_t>::min();
                for (uint32_t rg = 0u; rg < tz->rg_count(); ++rg) {
                    const TzdbRgZoneMap &zm = tz->chunk(cidx, rg).zone_map;
                    if (zm.distinct_count > max_rg) max_rg = zm.distinct_count;
                    sum_rg = (sum_rg <= input_row_count - zm.distinct_count) ? (sum_rg + zm.distinct_count) : input_row_count;
                    if (zm.has_min_max != 0u && zm.is_floating == 0u && zm.is_unsigned == 0u) {
                        if (zm.min_i64 < gmin) gmin = zm.min_i64;
                        if (zm.max_i64 > gmax) gmax = zm.max_i64;
                    } else all_mm = false;
                }
                if (max_rg > 0ULL) {
                    uint64_t ze = sum_rg;
                    if (has_filter && tz->total_rows() > 0ULL) {
                        const double sel = std::min(1.0, static_cast<double>(input_row_count) / static_cast<double>(tz->total_rows()));
                        ze = std::max<uint64_t>(64ULL, static_cast<uint64_t>(static_cast<double>(sum_rg) * sel));
                    } else if (sum_rg > max_rg * 8ULL && est > max_rg) {
                        ze = std::max<uint64_t>(est, max_rg * 2ULL);
                    }
                    zm_k = std::min<uint64_t>(input_row_count, ze);
                }
                if (all_mm && gmin <= gmax) {
                    const uint64_t span = static_cast<uint64_t>(gmax) - static_cast<uint64_t>(gmin);
                    if (tdiv > 0ULL) upd_u((span / tdiv) + 3ULL);
                    else if (span < std::numeric_limits<uint64_t>::max() - 2ULL) upd_u(span + 2ULL);
                }
            }
        }
        if (zm_k > max_zm) max_zm = zm_k;
        if (up_k == 0ULL) all_up = false;
        else if (!up_ovf) {
            if (prod_upper > std::numeric_limits<uint64_t>::max() / up_k) up_ovf = true;
            else prod_upper *= up_k;
        }
    }
    if (max_zm > 0ULL) est = std::max<uint64_t>(est, std::min<uint64_t>(input_row_count, max_zm));
    if (all_up && !up_ovf && prod_upper > 0ULL && (est == 0ULL || prod_upper < est)) {
        est = std::min<uint64_t>(input_row_count, prod_upper);
    }
    return est;
}

} // namespace ops_detail

uint64_t EstimateGroupedAggNdv(ExecRuntimeState &state, const ExecNode &agg_node,
                               uint64_t input_row_count) {
    if (agg_node.groups.empty() || input_row_count == 0ULL) return 1ULL;
    std::vector<const Expression *> key_exprs; key_exprs.reserve(agg_node.groups.size());
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) key_exprs.push_back(agg_node.groups[k].get());
    const ExecNode *child = (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    const uint64_t opt_hint = (agg_node.has_estimated_cardinality && agg_node.estimated_cardinality > 0ULL)
                                  ? agg_node.estimated_cardinality : 0ULL;
    return ops_detail::EstimateKeyExprsNdv(state, child, key_exprs, input_row_count, opt_hint);
}

} // namespace tenzza
} // namespace duckdb
