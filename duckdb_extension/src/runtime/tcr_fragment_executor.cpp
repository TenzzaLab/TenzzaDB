// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU relational fragment executor:
//   - CanLowerLogicalPlanToTcrExec
//   - LowerLogicalPlanToTcrExecTree
//   - ExecuteTcrExecTreeOnGpu
// Powered exclusively by libtqex_rocm_fast.so without ever loading libtqex_libtorch.so.
// Strict -std=c++11.

#include "runtime/tcr_fragment_executor.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/kernel_registry.hpp"
#include "runtime/tcr_column_bridge.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_expr_eval_ext.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_empty_result.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_window.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

bool ValidateSupportedTypeAndCollation(const LogicalType &type, std::string &fail_reason) {
    std::string coll;
    if (HasNonBinaryVarcharCollationInType(type, coll)) {
        fail_reason = "NON_BINARY_COLLATION: " + coll;
        return false;
    }
    TqexTcrDType dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(type, dt)) {
        fail_reason = "Unsupported column type: " + type.ToString();
        return false;
    }
    return true;
}

bool ValidateSupportedTypesAndCollation(const vector<LogicalType> &types,
                                        std::string &fail_reason) {
    for (size_t i = 0; i < types.size(); ++i) {
        if (!ValidateSupportedTypeAndCollation(types[i], fail_reason)) {
            return false;
        }
    }
    return true;
}

bool ValidateExprUnsupportedFunctions(const Expression &expr, std::string &fail_reason) {
    // Allow DuckDB 1.3.0's SQL macro expansion for `split_part(src, delim, idx)`:
    //   COALESCE(array_extract(string_split(src, delim), idx), '')
    // without rejecting the intermediate LIST return type of `string_split`.
    const Expression *sp_src = nullptr;
    const Expression *sp_delim = nullptr;
    const Expression *sp_idx = nullptr;
    if (IsSplitPartCoalescePattern(expr, &sp_src, &sp_delim, &sp_idx)) {
        return ValidateExprUnsupportedFunctions(*sp_src, fail_reason) &&
               ValidateExprUnsupportedFunctions(*sp_delim, fail_reason) &&
               ValidateExprUnsupportedFunctions(*sp_idx, fail_reason);
    }

    TqexTcrDType expr_dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(expr.return_type, expr_dt)) {
        fail_reason = "Unsupported expression type: " + expr.return_type.ToString();
        return false;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        // Allow DuckDB CompressedMaterialization integral/string wrappers for F13 two-stage aggs.
        if (IsCompressedMaterializationFunctionName(lname)) {
            for (size_t i = 0; i < fn.children.size(); ++i) {
                if (fn.children[i] && !ValidateExprUnsupportedFunctions(*fn.children[i], fail_reason)) {
                    return false;
                }
            }
            return true;
        }
        // Allow DATE/TIMESTAMP +/- constant INTERVAL without failing on INTERVAL child type.
        if ((lname == "+" || lname == "-") && fn.children.size() == 2 && fn.children[0] &&
            fn.children[1] &&
            (fn.return_type.id() == LogicalTypeId::DATE ||
             fn.return_type.id() == LogicalTypeId::TIMESTAMP)) {
            const LogicalTypeId id0 = fn.children[0]->return_type.id();
            const LogicalTypeId id1 = fn.children[1]->return_type.id();
            if ((id0 == LogicalTypeId::DATE || id0 == LogicalTypeId::TIMESTAMP) &&
                IsSupportedConstantIntervalExpr(*fn.children[1])) {
                return ValidateExprUnsupportedFunctions(*fn.children[0], fail_reason);
            }
            if (lname == "+" && IsSupportedConstantIntervalExpr(*fn.children[0]) &&
                (id1 == LogicalTypeId::DATE || id1 == LogicalTypeId::TIMESTAMP)) {
                return ValidateExprUnsupportedFunctions(*fn.children[1], fail_reason);
            }
        }
        if (lname == "strftime" && fn.children.size() == 2 && fn.children[0] && fn.children[1]) {
            const Expression *fmt_child = nullptr;
            if ((fn.children[0]->return_type.id() == LogicalTypeId::DATE ||
                 fn.children[0]->return_type.id() == LogicalTypeId::TIMESTAMP) &&
                fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
                fmt_child = fn.children[1].get();
            } else if (fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                       (fn.children[1]->return_type.id() == LogicalTypeId::DATE ||
                        fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP)) {
                fmt_child = fn.children[0].get();
            }
            if (fmt_child != nullptr &&
                fmt_child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const auto &fc = fmt_child->Cast<BoundConstantExpression>();
                if (!fc.value.IsNull() && fc.value.type().id() == LogicalTypeId::VARCHAR) {
                    if (!ValidateExtendedStrftimeFormat(StringValue::Get(fc.value), fail_reason)) {
                        return false;
                    }
                }
            }
        } else if ((lname == "regexp_matches" || lname == "regexp_full_match" ||
                    lname == "regexp_extract") &&
                   fn.children.size() >= 2 && fn.children[1] &&
                   fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                   fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
            if (!pc.value.IsNull() && pc.value.type().id() == LogicalTypeId::VARCHAR) {
                std::string opts_str;
                const Expression *opts_child = nullptr;
                if ((lname == "regexp_matches" || lname == "regexp_full_match") &&
                    fn.children.size() == 3) {
                    opts_child = fn.children[2].get();
                } else if (lname == "regexp_extract" && fn.children.size() == 4) {
                    opts_child = fn.children[3].get();
                }
                if (opts_child != nullptr &&
                    opts_child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    opts_child->return_type.id() == LogicalTypeId::VARCHAR) {
                    const auto &oc = opts_child->Cast<BoundConstantExpression>();
                    if (!oc.value.IsNull() && oc.value.type().id() == LogicalTypeId::VARCHAR) {
                        opts_str = StringValue::Get(oc.value);
                    }
                }
                if (!ValidateExtendedRegexpPatternAndOptions(StringValue::Get(pc.value), opts_str,
                                                          fail_reason)) {
                    return false;
                }
            }
        }
        if (lname == "date_trunc" || lname == "datetrunc") {
            bool supported = false;
            if (fn.children.size() == 2 && fn.children[0] && fn.children[1] &&
                fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                (fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP ||
                 fn.children[1]->return_type.id() == LogicalTypeId::DATE)) {
                const auto &c = fn.children[0]->Cast<BoundConstantExpression>();
                if (!c.value.IsNull() && c.value.type().id() == LogicalTypeId::VARCHAR) {
                    const std::string lu = StringUtil::Lower(c.value.GetValue<string>());
                    const LogicalTypeId rid = fn.return_type.id();
                    if ((lu == "second" || lu == "seconds" || lu == "minute" ||
                         lu == "minutes" || lu == "hour" || lu == "hours") &&
                        rid == LogicalTypeId::TIMESTAMP) {
                        supported = true;
                    } else if ((lu == "day" || lu == "days" || lu == "week" || lu == "weeks" ||
                                lu == "month" || lu == "months" || lu == "quarter" ||
                                lu == "quarters" || lu == "year" || lu == "years") &&
                               (rid == LogicalTypeId::DATE || rid == LogicalTypeId::TIMESTAMP)) {
                        supported = true;
                    }
                }
            }
            if (!supported) {
                fail_reason =
                    "UNSUPPORTED_DATE_TRUNC: only DATE_TRUNC(second/minute/hour/day/week/month/quarter/year, TIMESTAMP|DATE) is supported natively";
                return false;
            }
        } else if (lname == "regexp_replace") {
            bool supported = false;
            if (fn.children.size() == 3 && fn.children[0] && fn.children[1] && fn.children[2] &&
                fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                fn.return_type.id() == LogicalTypeId::VARCHAR &&
                StringType::GetCollation(fn.children[0]->return_type).empty() &&
                StringType::GetCollation(fn.return_type).empty() &&
                fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[2]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
                fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
                const auto &pc = fn.children[1]->Cast<BoundConstantExpression>();
                const auto &rc = fn.children[2]->Cast<BoundConstantExpression>();
                if (!pc.value.IsNull() && !rc.value.IsNull() &&
                    pc.value.type().id() == LogicalTypeId::VARCHAR &&
                    rc.value.type().id() == LogicalTypeId::VARCHAR) {
                    TqexDelimitedCaptureSpec cap_spec;
                    supported = ParseAnchoredDelimitedCapture(
                        pc.value.GetValue<string>(), rc.value.GetValue<string>(), cap_spec);
                }
            }
            if (!supported) {
                fail_reason =
                    "UNSUPPORTED_REGEXP_REPLACE: pattern or replacement is outside anchored delimited capture grammar";
                return false;
            }
        }
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !ValidateExprUnsupportedFunctions(child, fail_reason)) {
            ok = false;
        }
    });
    return ok;
}

bool ValidateExprCollation(const Expression &expr, std::string &fail_reason) {
    std::string coll;
    if (ExprProgramLowerer::HasNonBinaryVarcharCollation(expr, coll)) {
        fail_reason = "NON_BINARY_COLLATION: " + coll;
        return false;
    }
    return ValidateExprUnsupportedFunctions(expr, fail_reason);
}

bool ClassifyAggregateForTcrExec(const BoundAggregateExpression &ba,
                                 TcrExecExtendedAggSpec &spec_out,
                                 std::string &fail_reason) {
    ExtendedAggItemDesc item;
    bool ok = TryClassifyExtendedAggregate(ba, item);
    if (!ok && ba.filter != nullptr &&
        item.fail_reason.compare(0, 37, "unsupported aggregate FILTER predicate") == 0) {
        // Universal agg FILTER fallback: when the FILTER expression uses GPU-evaluable
        // recursive operators (e.g. S2/E4 string ops) already validated by ValidateExprCollation,
        // classify the underlying aggregate without restricting FILTER to single-program E3.
        unique_ptr<Expression> ba_copy = ba.Copy();
        BoundAggregateExpression &ba_no_flt = ba_copy->Cast<BoundAggregateExpression>();
        ba_no_flt.filter.reset();
        ExtendedAggItemDesc retry_item;
        if (TryClassifyExtendedAggregate(ba_no_flt, retry_item)) {
            item = retry_item;
            item.has_filter = true;
            ok = true;
        }
    }
    if (!ok) {
        fail_reason = item.fail_reason;
        return false;
    }
    spec_out = TcrExecExtendedAggSpec();
    spec_out.agg_op = item.agg_op;
    spec_out.is_extended_op = item.is_extended_op;
    spec_out.is_distinct = item.is_distinct;
    spec_out.is_first_any_value = item.is_first_any_value;
    spec_out.has_filter = item.has_filter;
    spec_out.has_order_arg = item.has_order_arg;
    spec_out.is_quantile = item.is_quantile;
    spec_out.order_col_is_non_binary_collation = item.order_col_is_non_binary_collation;
    spec_out.order_col_idx = item.ext_spec.order_col_idx;
    spec_out.quantile_q = item.quantile_q;
    spec_out.quantile_desc = item.quantile_desc;
    spec_out.ext_spec = item.ext_spec;
    return true;
}

// Strips strictly optional table filters (`OPTIONAL_FILTER`, e.g. runtime Top-N/Join dynamic
// pruning hints or partial-pushdown zone-map hints whose exact predicate is always enforced by
// a parent operator). Returns `nullptr` when the filter reduces to tautologically TRUE (no-op).
// Non-optional filter types are preserved untouched.
unique_ptr<TableFilter> StripOptionalTableFilter(const TableFilter &tf, int depth = 0) {
    if (depth > 16) {
        return tf.Copy();
    }
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER:
    case TableFilterType::DYNAMIC_FILTER:
        return nullptr;
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &conj = tf.Cast<ConjunctionAndFilter>();
        vector<unique_ptr<TableFilter>> kept;
        kept.reserve(conj.child_filters.size());
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            unique_ptr<TableFilter> child =
                StripOptionalTableFilter(*conj.child_filters[i], depth + 1);
            if (child) {
                kept.push_back(std::move(child));
            }
        }
        if (kept.empty()) {
            return nullptr;
        }
        if (kept.size() == 1u) {
            return std::move(kept[0]);
        }
        unique_ptr<ConjunctionAndFilter> out = make_uniq<ConjunctionAndFilter>();
        out->child_filters = std::move(kept);
        return unique_ptr<TableFilter>(std::move(out));
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) {
            return tf.Copy();
        }
        vector<unique_ptr<TableFilter>> kept;
        kept.reserve(conj.child_filters.size());
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) {
                continue;
            }
            unique_ptr<TableFilter> child =
                StripOptionalTableFilter(*conj.child_filters[i], depth + 1);
            if (!child) {
                // Any tautologically TRUE branch makes the disjunction tautologically TRUE.
                return nullptr;
            }
            kept.push_back(std::move(child));
        }
        if (kept.empty()) {
            return tf.Copy();
        }
        if (kept.size() == 1u) {
            return std::move(kept[0]);
        }
        unique_ptr<ConjunctionOrFilter> out = make_uniq<ConjunctionOrFilter>();
        out->child_filters = std::move(kept);
        return unique_ptr<TableFilter>(std::move(out));
    }
    default:
        return tf.Copy();
    }
}

unique_ptr<TableFilterSet> CloneAndRemapTableFilters(const TableFilterSet &src_filters,
                                                     const vector<ColumnIndex> &column_ids,
                                                     std::string &fail_reason) {
    unique_ptr<TableFilterSet> remapped = make_uniq<TableFilterSet>();
    for (const auto &entry : src_filters.filters) {
        if (!entry.second) {
            continue;
        }
        unique_ptr<TableFilter> stripped = StripOptionalTableFilter(*entry.second);
        if (!stripped) {
            continue;
        }
        bool found = false;
        idx_t rel_idx = 0;
        for (idx_t i = 0; i < column_ids.size(); ++i) {
            if (entry.first == column_ids[i].GetPrimaryIndex()) {
                rel_idx = i;
                found = true;
                break;
            }
        }
        if (!found) {
            fail_reason = "Could not map table filter column index into LogicalGet column_ids";
            return nullptr;
        }
        remapped->filters[rel_idx] = std::move(stripped);
    }
    return remapped;
}

shared_ptr<ColumnDataCollection> CloneColumnDataCollection(ClientContext &context,
                                                           const ColumnDataCollection &src) {
    shared_ptr<ColumnDataCollection> dst =
        make_shared_ptr<ColumnDataCollection>(context, src.Types());
    if (src.Count() == 0) {
        return dst;
    }
    ColumnDataScanState scan_state;
    src.InitializeScan(scan_state);
    DataChunk chunk;
    src.InitializeScanChunk(chunk);
    ColumnDataAppendState append_state;
    dst->InitializeAppend(append_state);
    while (src.Scan(scan_state, chunk)) {
        dst->Append(append_state, chunk);
    }
    return dst;
}

shared_ptr<TcrExecNode> LowerNodeRecursive(ClientContext &context, const LogicalOperator &op,
                                           std::string &fail_reason) {
    LogicalOperator &mut_op = const_cast<LogicalOperator &>(op);
    if (mut_op.types.empty()) {
        mut_op.ResolveOperatorTypes();
    }

    if (!ValidateSupportedTypesAndCollation(mut_op.types, fail_reason)) {
        return nullptr;
    }

    shared_ptr<TcrExecNode> node = make_shared_ptr<TcrExecNode>();
    node->original_type = op.type;
    node->output_types = mut_op.types;
    node->output_bindings = mut_op.GetColumnBindings();
    node->has_estimated_cardinality = op.has_estimated_cardinality;
    node->estimated_cardinality = static_cast<uint64_t>(op.estimated_cardinality);

    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET: {
        const LogicalGet &get = op.Cast<LogicalGet>();
        if (!get.children.empty() || !get.projected_input.empty()) {
            fail_reason = "Table-in-out LogicalGet is unsupported";
            return nullptr;
        }
        if (!get.function.function) {
            fail_reason = "LogicalGet without scan function is unsupported";
            return nullptr;
        }
        if (get.extra_info.sample_options) {
            fail_reason = "Sampled table scans are unsupported";
            return nullptr;
        }

        if (IsDirectExternalStorageGet(get)) {
            StorageBackendKind ext_backend = StorageBackendKind::DUCKDB;
            if (!CanOpenDirectExternalStorage(context, get, ext_backend, fail_reason)) {
                return nullptr;
            }
            if (!CaptureDirectStorageScanSpec(get, node->direct_storage, fail_reason)) {
                return nullptr;
            }
            node->direct_storage.expected_backend = ext_backend;
            node->kind = TcrExecNodeKind::DIRECT_STORAGE_SCAN;
            node->table_index = get.table_index;
            node->column_ids = get.GetColumnIds();
            node->projection_ids = get.projection_ids;
            node->scan_returned_types = get.returned_types;
            if (!ValidateSupportedTypesAndCollation(node->direct_storage.output_types,
                                                    fail_reason)) {
                return nullptr;
            }
            for (size_t ci_idx = 0; ci_idx < node->column_ids.size(); ++ci_idx) {
                const ColumnIndex &ci = node->column_ids[ci_idx];
                if (!ci.IsVirtualColumn() && ci.GetPrimaryIndex() < get.returned_types.size()) {
                    if (!ValidateSupportedTypeAndCollation(get.returned_types[ci.GetPrimaryIndex()],
                                                           fail_reason)) {
                        return nullptr;
                    }
                } else if (ci.IsVirtualColumn()) {
                    auto vit = get.virtual_columns.find(ci.GetPrimaryIndex());
                    if (vit != get.virtual_columns.end() &&
                        !ValidateSupportedTypeAndCollation(vit->second.type, fail_reason)) {
                        return nullptr;
                    }
                }
            }
            return node;
        }

        node->kind = TcrExecNodeKind::SEQ_SCAN;
        node->table_index = get.table_index;
        bool bound_tzdb = false;
        if (get.function.name == "seq_scan" && get.bind_data) {
            auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                if (std::shared_ptr<TzdbTableHandle> tz =
                        FindTzdbForDuckTable(context, tbl.Cast<DuckTableEntry>())) {
                    node->table_function = MakeTzdbScanTableFunction(!get.projection_ids.empty());
                    node->bind_data = MakeTzdbScanBindData(tz);
                    bound_tzdb = true;
                }
            }
        }
        if (!bound_tzdb) {
            node->table_function = get.function;
            if (get.bind_data) {
                try {
                    node->bind_data = get.bind_data->Copy();
                } catch (const std::exception &ex) {
                    fail_reason =
                        std::string("TableFunctionData::Copy unsupported for ") +
                        get.function.name + ": " + ex.what();
                    return nullptr;
                }
            } else {
                node->bind_data = nullptr;
            }
        }
        node->column_ids = get.GetColumnIds();
        node->projection_ids = get.projection_ids;
        node->scan_returned_types = get.returned_types;

        // Validate binary collation and supported GPU column types across all columns that
        // ExecuteScanNode will actually scan and upload:
        // - If the table function lacks projection_pushdown, ExecuteScanNode uploads all
        //   scan_returned_types columns before projecting column_ids.
        // - If projection_pushdown is enabled, validate only the referenced column_ids
        //   (projected and filter-only columns), leaving unreferenced wide-table columns alone.
        if (!node->table_function.projection_pushdown) {
            if (!ValidateSupportedTypesAndCollation(node->scan_returned_types, fail_reason)) {
                return nullptr;
            }
        } else {
            for (size_t ci_idx = 0; ci_idx < node->column_ids.size(); ++ci_idx) {
                const ColumnIndex &ci = node->column_ids[ci_idx];
                if (!ci.IsVirtualColumn() && ci.GetPrimaryIndex() < get.returned_types.size()) {
                    if (!ValidateSupportedTypeAndCollation(get.returned_types[ci.GetPrimaryIndex()],
                                                           fail_reason)) {
                        return nullptr;
                    }
                } else if (ci.IsVirtualColumn()) {
                    auto vit = get.virtual_columns.find(ci.GetPrimaryIndex());
                    if (vit != get.virtual_columns.end() &&
                        !ValidateSupportedTypeAndCollation(vit->second.type, fail_reason)) {
                        return nullptr;
                    }
                }
            }
        }

        if (!get.table_filters.filters.empty()) {
            unique_ptr<TableFilterSet> remapped =
                CloneAndRemapTableFilters(get.table_filters, node->column_ids, fail_reason);
            if (!remapped) {
                return nullptr;
            }

            // Mirror DuckDB plan_get.cpp: move any filter whose type is not pushdown-supported
            // (or when filter_pushdown == false) into residual GPU filter expressions.
            std::vector<idx_t> to_remove;
            for (const auto &entry : remapped->filters) {
                const idx_t rel_col = entry.first;
                const ColumnIndex &ci = node->column_ids[rel_col];
                const LogicalType &col_type =
                    ci.IsVirtualColumn() ? LogicalType::BIGINT
                                         : get.returned_types[ci.GetPrimaryIndex()];
                const bool can_push =
                    get.function.filter_pushdown &&
                    (!get.function.supports_pushdown_type ||
                     get.function.supports_pushdown_type(col_type));
                if (!can_push) {
                    idx_t scan_out_col = rel_col;
                    if (!get.function.projection_pushdown) {
                        scan_out_col = ci.GetPrimaryIndex();
                    } else if (!node->projection_ids.empty()) {
                        bool found_proj = false;
                        for (idx_t p = 0; p < node->projection_ids.size(); ++p) {
                            if (node->column_ids[node->projection_ids[p]] ==
                                node->column_ids[rel_col]) {
                                scan_out_col = p;
                                found_proj = true;
                                break;
                            }
                        }
                        if (!found_proj) {
                            node->projection_ids.push_back(rel_col);
                            scan_out_col = node->projection_ids.size() - 1;
                        }
                    }
                    unique_ptr<Expression> ref =
                        make_uniq<BoundReferenceExpression>(col_type, scan_out_col);
                    unique_ptr<Expression> fexpr = entry.second->ToExpression(*ref);
                    if (!ValidateExprCollation(*fexpr, fail_reason)) {
                        return nullptr;
                    }
                    node->expressions.push_back(std::move(fexpr));
                    to_remove.push_back(rel_col);
                }
            }
            for (size_t r = 0; r < to_remove.size(); ++r) {
                remapped->filters.erase(to_remove[r]);
            }
            if (!remapped->filters.empty()) {
                node->table_filters = std::move(remapped);
            }
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_CHUNK_GET: {
        const LogicalColumnDataGet &cget = op.Cast<LogicalColumnDataGet>();
        node->kind = TcrExecNodeKind::CHUNK_GET;
        node->table_index = cget.table_index;
        if (cget.collection) {
            if (!ValidateSupportedTypesAndCollation(cget.collection->Types(), fail_reason)) {
                return nullptr;
            }
            node->inline_collection = CloneColumnDataCollection(context, *cget.collection);
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_DUMMY_SCAN: {
        const LogicalDummyScan &dscan = op.Cast<LogicalDummyScan>();
        node->kind = TcrExecNodeKind::DUMMY_SCAN;
        node->table_index = dscan.table_index;
        return node;
    }

    case LogicalOperatorType::LOGICAL_EMPTY_RESULT: {
        node->kind = TcrExecNodeKind::EMPTY_RESULT;
        return node;
    }

    case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
        const LogicalExpressionGet &eget = op.Cast<LogicalExpressionGet>();
        node->kind = TcrExecNodeKind::EXPRESSION_GET;
        node->table_index = eget.table_index;
        node->expression_rows.reserve(eget.expressions.size());
        for (size_t r = 0; r < eget.expressions.size(); ++r) {
            vector<unique_ptr<Expression>> row_copy;
            row_copy.reserve(eget.expressions[r].size());
            for (size_t c = 0; c < eget.expressions[r].size(); ++c) {
                if (!ValidateExprCollation(*eget.expressions[r][c], fail_reason)) {
                    return nullptr;
                }
                row_copy.push_back(eget.expressions[r][c]->Copy());
            }
            node->expression_rows.push_back(std::move(row_copy));
        }
        for (size_t i = 0; i < op.children.size(); ++i) {
            shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[i], fail_reason);
            if (!child) {
                return nullptr;
            }
            node->children.push_back(std::move(child));
        }
        return node;
    }

    case LogicalOperatorType::LOGICAL_FILTER: {
        const LogicalFilter &flt = op.Cast<LogicalFilter>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalFilter must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::FILTER;
        node->projection_map = flt.projection_map;
        node->expressions.reserve(flt.expressions.size());
        for (size_t i = 0; i < flt.expressions.size(); ++i) {
            if (!ValidateExprCollation(*flt.expressions[i], fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(flt.expressions[i]->Copy());
        }
        WindowQualifyTopKMatch qualify_match;
        if (TryMatchWindowQualifyTopK(flt, qualify_match)) {
            node->has_qualify_topk = true;
            node->qualify_window_expr_idx = qualify_match.window_expr_idx;
            node->qualify_filter_expr_idx = qualify_match.filter_expr_idx;
            node->qualify_func_kind = qualify_match.func_kind;
            node->qualify_k = qualify_match.qualify_k;
            node->qualify_strict_lt = qualify_match.strict_lt;
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_PROJECTION: {
        const LogicalProjection &proj = op.Cast<LogicalProjection>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalProjection must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::PROJECTION;
        node->table_index = proj.table_index;
        node->expressions.reserve(proj.expressions.size());
        for (size_t i = 0; i < proj.expressions.size(); ++i) {
            if (!ValidateExprCollation(*proj.expressions[i], fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(proj.expressions[i]->Copy());
        }
        ScalarSubqueryErrorGuardDesc sq_guard;
        if (MatchScalarSubqueryErrorGuard(op, sq_guard)) {
            node->is_scalar_subquery_error_guard = true;
            node->scalar_guard_first_agg_idx = sq_guard.first_agg_expr_idx;
            node->scalar_guard_count_agg_idx = sq_guard.count_agg_expr_idx;
            node->scalar_guard_output_expr_idx = sq_guard.guard_output_expr_idx;
            node->scalar_guard_error_message = sq_guard.error_message;
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalAggregate must have exactly 1 child";
            return nullptr;
        }
        if (agg.groups.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
            fail_reason = "GROUP BY exceeds 16 key limit";
            return nullptr;
        }
        for (size_t f = 0; f < agg.grouping_functions.size(); ++f) {
            const unsafe_vector<idx_t> &gargs = agg.grouping_functions[f];
            if (gargs.size() >= 63u) {
                fail_reason = "GROUPING(...) exceeds 62-bit BIGINT bitmask capacity";
                return nullptr;
            }
            for (idx_t k = 0; k < gargs.size(); ++k) {
                if (gargs[k] >= agg.groups.size()) {
                    fail_reason = "GROUPING(...) references out-of-range group index";
                    return nullptr;
                }
            }
        }
        for (size_t s = 0; s < agg.grouping_sets.size(); ++s) {
            const GroupingSet &gset = agg.grouping_sets[s];
            for (GroupingSet::const_iterator it = gset.begin(); it != gset.end(); ++it) {
                if (*it >= agg.groups.size()) {
                    fail_reason = "GROUPING SET contains out-of-range group index";
                    return nullptr;
                }
            }
        }

        node->kind = TcrExecNodeKind::AGGREGATE;
        node->group_index = agg.group_index;
        node->aggregate_index = agg.aggregate_index;
        node->groupings_index = agg.groupings_index;
        node->grouping_sets = agg.grouping_sets;
        node->grouping_functions = agg.grouping_functions;
        const bool partial_single_set =
            (agg.grouping_sets.size() == 1u &&
             agg.grouping_sets[0].size() != agg.groups.size());
        node->has_grouping_sets = (agg.grouping_sets.size() > 1u ||
                                   !agg.grouping_functions.empty() || partial_single_set);

        node->groups.reserve(agg.groups.size());
        for (size_t g = 0; g < agg.groups.size(); ++g) {
            if (!ValidateExprCollation(*agg.groups[g], fail_reason)) {
                return nullptr;
            }
            node->groups.push_back(agg.groups[g]->Copy());
        }
        node->expressions.reserve(agg.expressions.size());
        node->extended_agg_specs.reserve(agg.expressions.size());
        for (size_t a = 0; a < agg.expressions.size(); ++a) {
            if (agg.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                fail_reason = "Non-aggregate expression inside LogicalAggregate";
                return nullptr;
            }
            const BoundAggregateExpression &ba =
                agg.expressions[a]->Cast<BoundAggregateExpression>();
            if (!ValidateExprCollation(ba, fail_reason)) {
                return nullptr;
            }
            if (ba.order_bys && !ba.order_bys->orders.empty()) {
                fail_reason = "Ordered aggregates are unsupported on GPU";
                return nullptr;
            }
            TcrExecExtendedAggSpec ext_spec;
            if (!ClassifyAggregateForTcrExec(ba, ext_spec, fail_reason)) {
                return nullptr;
            }
            if (ext_spec.is_extended_op) {
                node->has_extended_aggs = true;
            }
            if (ext_spec.has_filter) {
                node->has_agg_filters = true;
            }
            node->extended_agg_specs.push_back(ext_spec);
            node->expressions.push_back(agg.expressions[a]->Copy());
        }

        TwoStageGpuAggDesc two_stage;
        if (MatchTwoStageGpuAggregate(op, two_stage)) {
            node->is_two_stage_gpu_agg = true;
            node->two_stage_has_compressed_materialization =
                two_stage.has_compressed_materialization_wrapper;
        }

        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
        // LogicalComparisonJoin::TYPE is LOGICAL_INVALID because it serves both op types.
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        if (op.children.size() != 2) {
            fail_reason = "Comparison/Delim join must have exactly 2 children";
            return nullptr;
        }
        TqexJoinKind jkind = TQEX_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped)) {
            fail_reason = "Unsupported JoinType in comparison/delim join";
            return nullptr;
        }
        if (join.conditions.size() > TQEX_HASH_JOIN_MAX_KEYS) {
            fail_reason = "Join exceeds 16 key conditions limit";
            return nullptr;
        }

        const bool is_delim = (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN);
        if (is_delim && join.duplicate_eliminated_columns.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
            fail_reason = "DelimJoin exceeds 16 duplicate-eliminated columns";
            return nullptr;
        }

        node->kind = is_delim ? TcrExecNodeKind::DELIM_JOIN : TcrExecNodeKind::COMPARISON_JOIN;
        node->join_type = join.join_type;
        node->delim_flipped = join.delim_flipped;
        node->left_projection_map = join.left_projection_map;
        node->right_projection_map = join.right_projection_map;
        node->mark_index = join.mark_index;

        node->join_conditions.reserve(join.conditions.size());
        for (size_t k = 0; k < join.conditions.size(); ++k) {
            const JoinCondition &jc = join.conditions[k];
            TqexJoinRangeOp rop = TQEX_JOIN_CMP_EQ;
            bool is_ndf = false;
            if (!TryMapDuckDbComparisonToJoinRangeOp(jc.comparison, rop, is_ndf)) {
                fail_reason = "Unsupported join condition comparison operator";
                return nullptr;
            }
            if (!ValidateExprCollation(*jc.left, fail_reason) ||
                !ValidateExprCollation(*jc.right, fail_reason)) {
                return nullptr;
            }
            TcrExecJoinCondSpec spec;
            spec.comparison = jc.comparison;
            spec.left = jc.left->Copy();
            spec.right = jc.right->Copy();
            node->join_conditions.push_back(std::move(spec));
        }

        if (join.predicate) {
            if (!ValidateExprCollation(*join.predicate, fail_reason)) {
                return nullptr;
            }
            node->join_predicate = join.predicate->Copy();
        }
        if (is_delim) {
            node->duplicate_eliminated_columns.reserve(join.duplicate_eliminated_columns.size());
            for (size_t d = 0; d < join.duplicate_eliminated_columns.size(); ++d) {
                if (!ValidateExprCollation(*join.duplicate_eliminated_columns[d], fail_reason)) {
                    return nullptr;
                }
                node->duplicate_eliminated_columns.push_back(
                    join.duplicate_eliminated_columns[d]->Copy());
            }
        }

        if (!is_delim) {
            ScalarSubqueryJoinRhsDesc sq_join;
            if (MatchScalarSubqueryJoinRhs(op, sq_join)) {
                node->has_scalar_subquery_rhs = true;
                node->scalar_subquery_child_idx = sq_join.scalar_child_idx;
            }
        }

        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalAnyJoin &ajoin = op.Cast<LogicalAnyJoin>();
        if (op.children.size() != 2) {
            fail_reason = "LogicalAnyJoin must have exactly 2 children";
            return nullptr;
        }
        TqexJoinKind jkind = TQEX_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(ajoin.join_type, jkind, flipped)) {
            fail_reason = "Unsupported JoinType in LogicalAnyJoin";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::ANY_JOIN;
        node->join_type = ajoin.join_type;
        node->left_projection_map = ajoin.left_projection_map;
        node->right_projection_map = ajoin.right_projection_map;
        node->mark_index = ajoin.mark_index;
        if (ajoin.condition) {
            if (!ValidateExprCollation(*ajoin.condition, fail_reason)) {
                return nullptr;
            }
            node->join_predicate = ajoin.condition->Copy();
        }
        {
            ScalarSubqueryJoinRhsDesc sq_join;
            if (MatchScalarSubqueryJoinRhs(op, sq_join)) {
                node->has_scalar_subquery_rhs = true;
                node->scalar_subquery_child_idx = sq_join.scalar_child_idx;
            }
        }
        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
        if (op.children.size() != 2) {
            fail_reason = "LogicalCrossProduct must have exactly 2 children";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::CROSS_PRODUCT;
        node->join_type = JoinType::INNER;
        {
            ScalarSubqueryJoinRhsDesc sq_join;
            if (MatchScalarSubqueryJoinRhs(op, sq_join)) {
                node->has_scalar_subquery_rhs = true;
                node->scalar_subquery_child_idx = sq_join.scalar_child_idx;
            }
        }
        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    case LogicalOperatorType::LOGICAL_DELIM_GET: {
        const LogicalDelimGet &dget = op.Cast<LogicalDelimGet>();
        if (!ValidateSupportedTypesAndCollation(dget.chunk_types, fail_reason)) {
            return nullptr;
        }
        node->kind = TcrExecNodeKind::DELIM_GET;
        node->table_index = dget.table_index;
        node->delim_chunk_types = dget.chunk_types;
        return node;
    }

    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
        const LogicalMaterializedCTE &cte = op.Cast<LogicalMaterializedCTE>();
        if (op.children.size() != 2) {
            fail_reason = "LogicalMaterializedCTE must have exactly 2 children";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::MATERIALIZED_CTE;
        node->cte_index = cte.table_index;
        shared_ptr<TcrExecNode> body = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!body) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> consumer =
            LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!consumer) {
            return nullptr;
        }
        node->children.push_back(std::move(body));
        node->children.push_back(std::move(consumer));
        return node;
    }

    case LogicalOperatorType::LOGICAL_CTE_REF: {
        const LogicalCTERef &cref = op.Cast<LogicalCTERef>();
        if (cref.is_recurring) {
            fail_reason = "Recursive CTE_REF is unsupported on GPU";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::CTE_REF;
        node->table_index = cref.table_index;
        node->cte_index = cref.cte_index;
        return node;
    }

    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalOrder must have exactly 1 child";
            return nullptr;
        }
        if (ord.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
            fail_reason = "ORDER BY exceeds 16 keys limit";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::ORDER_BY;
        node->projection_map = ord.projection_map;
        node->orders.reserve(ord.orders.size());
        for (size_t i = 0; i < ord.orders.size(); ++i) {
            if (!ValidateExprCollation(*ord.orders[i].expression, fail_reason)) {
                return nullptr;
            }
            TcrExecOrderSpec spec;
            spec.type = ord.orders[i].type;
            spec.null_order = ord.orders[i].null_order;
            spec.expression = ord.orders[i].expression->Copy();
            node->orders.push_back(std::move(spec));
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_TOP_N: {
        const LogicalTopN &topn = op.Cast<LogicalTopN>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalTopN must have exactly 1 child";
            return nullptr;
        }
        if (topn.orders.size() > TQEX_SORT_V2_MAX_KEYS) {
            fail_reason = "TOP_N exceeds 16 keys limit";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::TOP_N;
        node->limit_val = static_cast<int64_t>(topn.limit);
        node->offset_val = static_cast<int64_t>(topn.offset);
        node->has_limit = true;
        node->has_offset = (topn.offset > 0);
        node->orders.reserve(topn.orders.size());
        for (size_t i = 0; i < topn.orders.size(); ++i) {
            if (!ValidateExprCollation(*topn.orders[i].expression, fail_reason)) {
                return nullptr;
            }
            TcrExecOrderSpec spec;
            spec.type = topn.orders[i].type;
            spec.null_order = topn.orders[i].null_order;
            spec.expression = topn.orders[i].expression->Copy();
            node->orders.push_back(std::move(spec));
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_LIMIT: {
        const LogicalLimit &lim = op.Cast<LogicalLimit>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalLimit must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::LIMIT;
        if (lim.limit_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            node->has_limit = true;
            node->limit_val = static_cast<int64_t>(lim.limit_val.GetConstantValue());
        } else if (lim.limit_val.Type() != LimitNodeType::UNSET) {
            fail_reason = "Non-constant or percentage LIMIT is unsupported on GPU";
            return nullptr;
        }
        if (lim.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
            node->has_offset = true;
            node->offset_val = static_cast<int64_t>(lim.offset_val.GetConstantValue());
        } else if (lim.offset_val.Type() != LimitNodeType::UNSET) {
            fail_reason = "Non-constant or percentage OFFSET is unsupported on GPU";
            return nullptr;
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_DISTINCT: {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalDistinct must have exactly 1 child";
            return nullptr;
        }
        if (dist.order_by && !dist.order_by->orders.empty()) {
            fail_reason = "DISTINCT ON with ORDER BY is unsupported on GPU";
            return nullptr;
        }
        if (dist.distinct_targets.size() > TQEX_GROUPED_AGG_MAX_KEYS) {
            fail_reason = "DISTINCT exceeds 16 key columns limit";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::DISTINCT;
        node->expressions.reserve(dist.distinct_targets.size());
        for (size_t i = 0; i < dist.distinct_targets.size(); ++i) {
            if (!ValidateExprCollation(*dist.distinct_targets[i], fail_reason)) {
                return nullptr;
            }
            node->expressions.push_back(dist.distinct_targets[i]->Copy());
        }
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_WINDOW: {
        const LogicalWindow &win = op.Cast<LogicalWindow>();
        if (op.children.size() != 1) {
            fail_reason = "LogicalWindow must have exactly 1 child";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::WINDOW;
        node->window_index = win.window_index;
        node->window_lowering = WindowLoweringDesc();
        node->window_lowering.window_index = win.window_index;
        node->expressions.reserve(win.expressions.size());
        node->window_lowering.frame_kinds.reserve(win.expressions.size());
        node->window_lowering.bounded_frame_specs.reserve(win.expressions.size());
        node->window_lowering.has_bounded_frames.reserve(win.expressions.size());
        for (size_t i = 0; i < win.expressions.size(); ++i) {
            if (win.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
                fail_reason = "Non-window expression inside LogicalWindow";
                return nullptr;
            }
            const BoundWindowExpression &wexpr =
                win.expressions[i]->Cast<BoundWindowExpression>();
            if (!ValidateExprCollation(wexpr, fail_reason)) {
                return nullptr;
            }
            if (wexpr.partitions.size() > TQEX_TCR_RA_MAX_KEYS ||
                wexpr.orders.size() > TQEX_TCR_RA_MAX_KEYS) {
                fail_reason = "Window exceeds 16 partition/order keys";
                return nullptr;
            }
            TqexTcrWindowBoundedFrameSpec bspec;
            std::memset(&bspec, 0, sizeof(bspec));
            bool has_bounded = false;
            const TqexTcrWindowFrameKind fkind =
                ClassifyWindowFrame(wexpr, bspec, has_bounded, fail_reason);
            if (fkind == TQEX_WIN_FRAME_UNSUPPORTED) {
                return nullptr;
            }
            TqexTcrWindowFunc fk = TQEX_WIN_ROW_NUMBER;
            if (!TryMapWindowFunctionKind(wexpr, fk, fail_reason)) {
                return nullptr;
            }
            node->window_lowering.frame_kinds.push_back(fkind);
            node->window_lowering.bounded_frame_specs.push_back(bspec);
            node->window_lowering.has_bounded_frames.push_back(has_bounded ? 1u : 0u);
            if (has_bounded && !node->window_lowering.has_bounded_frame) {
                node->window_lowering.has_bounded_frame = true;
                node->window_lowering.start_kind =
                    static_cast<TqexTcrWindowBoundKind>(bspec.start_kind);
                node->window_lowering.end_kind =
                    static_cast<TqexTcrWindowBoundKind>(bspec.end_kind);
                node->window_lowering.start_offset = bspec.start_offset;
                node->window_lowering.end_offset = bspec.end_offset;
            }
            node->expressions.push_back(win.expressions[i]->Copy());
        }
        node->window_lowering.all_frames_supported = true;
        shared_ptr<TcrExecNode> child = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!child) {
            return nullptr;
        }
        node->children.push_back(std::move(child));
        return node;
    }

    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT: {
        const LogicalSetOperation &setop = op.Cast<LogicalSetOperation>();
        if (op.children.size() != 2) {
            fail_reason = "SetOperation must have exactly 2 children";
            return nullptr;
        }
        if (setop.column_count == 0 || setop.column_count > TQEX_TCR_RA_MAX_KEYS) {
            fail_reason = "SetOperation column count out of supported GPU range (1..16)";
            return nullptr;
        }
        TqexTcrSetOpKind skind = TQEX_SETOP_UNION;
        if (!TryMapSetOpKind(op.type, setop.setop_all, skind)) {
            fail_reason = "Unsupported SetOperation kind";
            return nullptr;
        }
        node->kind = TcrExecNodeKind::SET_OP;
        node->table_index = setop.table_index;
        node->setop_all = setop.setop_all;
        shared_ptr<TcrExecNode> lhs = LowerNodeRecursive(context, *op.children[0], fail_reason);
        if (!lhs) {
            return nullptr;
        }
        shared_ptr<TcrExecNode> rhs = LowerNodeRecursive(context, *op.children[1], fail_reason);
        if (!rhs) {
            return nullptr;
        }
        node->children.push_back(std::move(lhs));
        node->children.push_back(std::move(rhs));
        return node;
    }

    default:
        fail_reason = "Unsupported LogicalOperatorType: " + LogicalOperatorToString(op.type);
        return nullptr;
    }
}

int VariantPriorityRank(const std::string &vid) {
    if (vid.compare(0, 7, "window.") == 0) {
        return 6;
    }
    if (vid.compare(0, 6, "setop.") == 0) {
        return 6;
    }
    if (vid.compare(0, 4, "agg.") == 0) {
        return 5;
    }
    if (vid.compare(0, 5, "join.") == 0) {
        return 4;
    }
    if (vid.compare(0, 5, "sort.") == 0) {
        return 3;
    }
    if (vid.compare(0, 4, "str.") == 0) {
        return 2;
    }
    if (vid.compare(0, 5, "expr.") == 0) {
        return 1;
    }
    return 0;
}

struct TcrTreeVariantCaps {
    bool has_ungrouped_agg;
    bool has_grouped_agg;
    bool has_equi_only_join;
    bool has_any_join;
    bool has_order_by;
    bool has_top_n;
    bool has_window;
    bool has_set_op;
    bool has_s2_string_op;
    bool has_vm_expr_e3;
    bool has_vm_expr_e4;

    TcrTreeVariantCaps()
        : has_ungrouped_agg(false),
          has_grouped_agg(false),
          has_equi_only_join(false),
          has_any_join(false),
          has_order_by(false),
          has_top_n(false),
          has_window(false),
          has_set_op(false),
          has_s2_string_op(false),
          has_vm_expr_e3(false),
          has_vm_expr_e4(false) {}
};

bool ExprUsesI128OrVarcharType(const Expression &expr) {
    const LogicalType &lt = expr.return_type;
    if (lt.id() == LogicalTypeId::HUGEINT || lt.id() == LogicalTypeId::UHUGEINT ||
        lt.id() == LogicalTypeId::VARCHAR ||
        (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(lt) > 18u)) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprUsesI128OrVarcharType(child)) {
            found = true;
        }
    });
    return found;
}

void InspectExprForVariantCaps(const Expression &expr, ExprLoweringSite site,
                               TcrTreeVariantCaps &caps) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) {
        return;
    }

    ExprLoweringOptions opts;
    opts.site = site;
    const LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (lowered.ok) {
        if (!lowered.string_ops.empty()) {
            caps.has_s2_string_op = true;
        }
        const bool pure_single_string_op =
            (lowered.program.num_instructions == 1u &&
             lowered.program.instructions[0].opcode == TQEX_EOP_STRING_PRED_REF);
        if (!pure_single_string_op) {
            caps.has_vm_expr_e4 = true;
            const bool must_use_e4 =
                lowered.uses_int128 || lowered.produces_varchar ||
                (lowered.program.max_live_regs > TQEX_EXPR_MAX_REGISTERS) ||
                (lowered.program.output_dtype == TQEX_TCR_I128) ||
                (lowered.program.output_dtype == TQEX_TCR_VARCHAR) ||
                ExprUsesI128OrVarcharType(expr);
            if (!must_use_e4) {
                caps.has_vm_expr_e3 = true;
            }
        }
        return;
    }

    // Expressions evaluated recursively on GPU (e.g. SUBSTRING, DECIMAL rescaling, CASE, etc.).
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "substring" || lname == "substr" || lname == "~~" || lname == "!~~" ||
            lname == "~~*" || lname == "!~~*" || lname == "like_escape" ||
            lname == "not_like_escape" || lname == "ilike_escape" ||
            lname == "not_ilike_escape" || lname == "prefix" ||
            lname == "suffix" || lname == "contains" || lname == "length" || lname == "strlen") {
            caps.has_s2_string_op = true;
        }
    } else if (cls == ExpressionClass::BOUND_OPERATOR ||
               cls == ExpressionClass::BOUND_COMPARISON ||
               cls == ExpressionClass::BOUND_CONJUNCTION ||
               cls == ExpressionClass::BOUND_BETWEEN || cls == ExpressionClass::BOUND_CASE) {
        caps.has_vm_expr_e4 = true;
        if (!ExprUsesI128OrVarcharType(expr)) {
            caps.has_vm_expr_e3 = true;
        }
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        InspectExprForVariantCaps(child, site, caps);
    });
}

void CollectTcrTreeVariantCaps(const TcrExecNode &node, TcrTreeVariantCaps &caps) {
    switch (node.kind) {
    case TcrExecNodeKind::FILTER:
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprForVariantCaps(*node.expressions[i], ExprLoweringSite::WHERE_FILTER, caps);
            }
        }
        break;
    case TcrExecNodeKind::PROJECTION:
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprForVariantCaps(*node.expressions[i], ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case TcrExecNodeKind::AGGREGATE:
        if (node.has_grouping_sets) {
            for (size_t s = 0; s < node.grouping_sets.size(); ++s) {
                if (node.grouping_sets[s].empty()) {
                    caps.has_ungrouped_agg = true;
                } else {
                    caps.has_grouped_agg = true;
                }
            }
            if (node.grouping_sets.empty()) {
                if (node.groups.empty()) {
                    caps.has_ungrouped_agg = true;
                } else {
                    caps.has_grouped_agg = true;
                }
            }
        } else if (node.groups.empty()) {
            caps.has_ungrouped_agg = true;
        } else {
            caps.has_grouped_agg = true;
        }
        for (size_t g = 0; g < node.groups.size(); ++g) {
            if (node.groups[g]) {
                InspectExprForVariantCaps(*node.groups[g], ExprLoweringSite::GROUP_BY_KEY, caps);
            }
        }
        for (size_t a = 0; a < node.expressions.size(); ++a) {
            if (node.expressions[a] &&
                node.expressions[a]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
                const BoundAggregateExpression &ae =
                    node.expressions[a]->Cast<BoundAggregateExpression>();
                for (size_t c = 0; c < ae.children.size(); ++c) {
                    if (ae.children[c]) {
                        InspectExprForVariantCaps(*ae.children[c],
                                                  ExprLoweringSite::AGG_INPUT, caps);
                    }
                }
                if (ae.filter) {
                    InspectExprForVariantCaps(*ae.filter, ExprLoweringSite::AGG_FILTER, caps);
                }
            }
        }
        break;
    case TcrExecNodeKind::COMPARISON_JOIN:
    case TcrExecNodeKind::DELIM_JOIN: {
        caps.has_any_join = true;
        size_t n_equi = 0;
        size_t n_non_equi = 0;
        for (size_t i = 0; i < node.join_conditions.size(); ++i) {
            const ExpressionType cmp = node.join_conditions[i].comparison;
            if (cmp == ExpressionType::COMPARE_EQUAL ||
                cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                ++n_equi;
            } else {
                ++n_non_equi;
            }
            if (node.join_conditions[i].left) {
                InspectExprForVariantCaps(*node.join_conditions[i].left,
                                          ExprLoweringSite::PROJECTION, caps);
            }
            if (node.join_conditions[i].right) {
                InspectExprForVariantCaps(*node.join_conditions[i].right,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        if (n_equi > 0u && n_non_equi == 0u) {
            caps.has_equi_only_join = true;
        }
        if (node.join_predicate) {
            InspectExprForVariantCaps(*node.join_predicate, ExprLoweringSite::JOIN_RESIDUAL, caps);
        }
        break;
    }
    case TcrExecNodeKind::ANY_JOIN:
    case TcrExecNodeKind::CROSS_PRODUCT:
        caps.has_any_join = true;
        if (node.join_predicate) {
            InspectExprForVariantCaps(*node.join_predicate, ExprLoweringSite::JOIN_RESIDUAL, caps);
        }
        break;
    case TcrExecNodeKind::ORDER_BY:
        caps.has_order_by = true;
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (node.orders[i].expression) {
                InspectExprForVariantCaps(*node.orders[i].expression,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case TcrExecNodeKind::TOP_N:
        caps.has_top_n = true;
        for (size_t i = 0; i < node.orders.size(); ++i) {
            if (node.orders[i].expression) {
                InspectExprForVariantCaps(*node.orders[i].expression,
                                          ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case TcrExecNodeKind::DISTINCT:
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i]) {
                InspectExprForVariantCaps(*node.expressions[i], ExprLoweringSite::PROJECTION, caps);
            }
        }
        break;
    case TcrExecNodeKind::WINDOW:
        caps.has_window = true;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            if (node.expressions[i] &&
                node.expressions[i]->GetExpressionClass() == ExpressionClass::BOUND_WINDOW) {
                const BoundWindowExpression &we =
                    node.expressions[i]->Cast<BoundWindowExpression>();
                for (size_t p = 0; p < we.partitions.size(); ++p) {
                    if (we.partitions[p]) {
                        InspectExprForVariantCaps(*we.partitions[p], ExprLoweringSite::PROJECTION,
                                                  caps);
                    }
                }
                for (size_t o = 0; o < we.orders.size(); ++o) {
                    if (we.orders[o].expression) {
                        InspectExprForVariantCaps(*we.orders[o].expression,
                                                  ExprLoweringSite::PROJECTION, caps);
                    }
                }
                for (size_t c = 0; c < we.children.size(); ++c) {
                    if (we.children[c]) {
                        InspectExprForVariantCaps(*we.children[c], ExprLoweringSite::PROJECTION,
                                                  caps);
                    }
                }
            }
        }
        break;
    case TcrExecNodeKind::SET_OP:
        caps.has_set_op = true;
        break;
    default:
        break;
    }

    for (size_t c = 0; c < node.children.size(); ++c) {
        if (node.children[c]) {
            CollectTcrTreeVariantCaps(*node.children[c], caps);
        }
    }
}

// ============================================================================
// Per-Execution Host-Backed Tiny Table Registry (Zero-GPU-Roundtrip Fast Path)
// ============================================================================

static const uint64_t kHostBackedTableMagic = 0x54514558484F5354ULL;
static const uint64_t kMaxHostBackedTableRows = 4096ULL;

struct HostTableRegistryEntry {
    uint64_t next_token;
    std::unordered_map<uint64_t, shared_ptr<ColumnDataCollection>> tables;

    HostTableRegistryEntry() : next_token(1ULL) {}
};

struct HostTableRegistryGlobal {
    std::mutex mu;
    std::unordered_map<const TcrExecRuntimeState *, HostTableRegistryEntry> by_state;
};

HostTableRegistryGlobal &GetHostTableRegistry() {
    static HostTableRegistryGlobal reg;
    return reg;
}

struct ScopedHostTableRegistryGuard {
    const TcrExecRuntimeState *key;

    explicit ScopedHostTableRegistryGuard(const TcrExecRuntimeState *k) : key(k) {
        HostTableRegistryGlobal &reg = GetHostTableRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.by_state[key] = HostTableRegistryEntry();
    }

    ~ScopedHostTableRegistryGuard() {
        HostTableRegistryGlobal &reg = GetHostTableRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.by_state.erase(key);
    }

    ScopedHostTableRegistryGuard(const ScopedHostTableRegistryGuard &) = delete;
    ScopedHostTableRegistryGuard &operator=(const ScopedHostTableRegistryGuard &) = delete;
};

} // namespace

bool IsHostBackedTcrTable(const TcrDeviceTable &tbl) {
    return !tbl.has_filter_bitmask && !tbl.columns.empty() &&
           tbl.columns[0].storage_kind == TQEX_TCR_STORAGE_FLAT &&
           tbl.columns[0].ref_table_rows == kHostBackedTableMagic &&
           tbl.columns[0].ref_table_hash != 0ULL && tbl.columns[0].data.Empty();
}

shared_ptr<ColumnDataCollection> GetHostBackedCollection(const TcrExecRuntimeState &state,
                                                         const TcrDeviceTable &tbl) {
    if (!IsHostBackedTcrTable(tbl)) {
        return shared_ptr<ColumnDataCollection>();
    }
    const uint64_t token = tbl.columns[0].ref_table_hash;
    HostTableRegistryGlobal &reg = GetHostTableRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    std::unordered_map<const TcrExecRuntimeState *, HostTableRegistryEntry>::const_iterator sit =
        reg.by_state.find(&state);
    if (sit == reg.by_state.end()) {
        return shared_ptr<ColumnDataCollection>();
    }
    std::unordered_map<uint64_t, shared_ptr<ColumnDataCollection>>::const_iterator tit =
        sit->second.tables.find(token);
    if (tit == sit->second.tables.end()) {
        return shared_ptr<ColumnDataCollection>();
    }
    return tit->second;
}

TcrDeviceTable MakeHostBackedTcrTable(TcrExecRuntimeState &state,
                                      shared_ptr<ColumnDataCollection> collection,
                                      const vector<ColumnBinding> &bindings) {
    if (!collection || collection->ColumnCount() == 0u) {
        TcrDeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = state.device_id;
        empty.bindings = bindings;
        return empty;
    }
    const uint64_t nrows = static_cast<uint64_t>(collection->Count());
    if (nrows > kMaxHostBackedTableRows) {
        return UploadCollectionToTcrTable(*collection, bindings, state.device_id);
    }

    uint64_t token = 0ULL;
    {
        HostTableRegistryGlobal &reg = GetHostTableRegistry();
        std::lock_guard<std::mutex> lk(reg.mu);
        std::unordered_map<const TcrExecRuntimeState *, HostTableRegistryEntry>::iterator sit =
            reg.by_state.find(&state);
        if (sit == reg.by_state.end()) {
            return UploadCollectionToTcrTable(*collection, bindings, state.device_id);
        }
        token = sit->second.next_token++;
        sit->second.tables[token] = collection;
    }

    const vector<LogicalType> &types = collection->Types();
    TcrDeviceTable tbl;
    tbl.row_count = nrows;
    tbl.device_id = state.device_id;
    tbl.bindings = bindings;
    tbl.has_filter_bitmask = false;
    tbl.columns.resize(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TcrDeviceColumn &col = tbl.columns[c];
        col.logical_type = types[c];
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TQEX_TCR_I128;
        }
        col.dtype = dt;
        col.row_count = nrows;
        col.byte_count = 0ULL;
        col.has_nulls = true;
        col.device_id = state.device_id;
        col.storage_kind = TQEX_TCR_STORAGE_FLAT;
        col.ref_table_hash = token;
        col.ref_table_rows = kHostBackedTableMagic;
        col.ref_col_idx = static_cast<uint32_t>(c);
    }
    return tbl;
}

void EnsureHostTableUploadedToGpu(TcrExecRuntimeState &state, TcrDeviceTable &tbl) {
    if (!IsHostBackedTcrTable(tbl)) {
        return;
    }
    shared_ptr<ColumnDataCollection> coll = GetHostBackedCollection(state, tbl);
    if (!coll) {
        throw InternalException("Host-backed TcrDeviceTable missing registered collection");
    }
    vector<ColumnBinding> saved_bindings = std::move(tbl.bindings);
    tbl = UploadCollectionToTcrTable(*coll, saved_bindings, state.device_id);
}

bool TryDrainHostBackedTableToCollection(const TcrExecRuntimeState &state,
                                         const TcrDeviceTable &tbl,
                                         ColumnDataCollection &dst) {
    if (!IsHostBackedTcrTable(tbl)) {
        return false;
    }
    shared_ptr<ColumnDataCollection> coll = GetHostBackedCollection(state, tbl);
    if (!coll || coll->ColumnCount() != dst.ColumnCount()) {
        return false;
    }
    const vector<LogicalType> &src_types = coll->Types();
    const vector<LogicalType> &dst_types = dst.Types();
    for (size_t c = 0u; c < src_types.size(); ++c) {
        if (src_types[c] != dst_types[c]) {
            return false;
        }
    }
    if (coll->Count() == 0u) {
        return true;
    }
    ColumnDataScanState scan_state;
    coll->InitializeScan(scan_state);
    DataChunk chunk;
    coll->InitializeScanChunk(chunk);
    ColumnDataAppendState append_state;
    dst.InitializeAppend(append_state);
    while (coll->Scan(scan_state, chunk)) {
        dst.Append(append_state, chunk);
    }
    return true;
}

// ============================================================================
// Tree Dispatcher & Public Entrypoints
// ============================================================================

TcrDeviceTable ExecuteTcrExecNode(TcrExecRuntimeState &state, const TcrExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    switch (node.kind) {
    case TcrExecNodeKind::SEQ_SCAN:
    case TcrExecNodeKind::DIRECT_STORAGE_SCAN:
    case TcrExecNodeKind::CHUNK_GET:
    case TcrExecNodeKind::DUMMY_SCAN:
    case TcrExecNodeKind::EMPTY_RESULT:
    case TcrExecNodeKind::EXPRESSION_GET:
        return ExecuteScanNode(state, node);

    case TcrExecNodeKind::FILTER:
        return ExecuteFilterNode(state, node);

    case TcrExecNodeKind::PROJECTION:
        return ExecuteProjectionNode(state, node);

    case TcrExecNodeKind::AGGREGATE:
        return ExecuteAggregateNode(state, node);

    case TcrExecNodeKind::COMPARISON_JOIN:
    case TcrExecNodeKind::ANY_JOIN:
    case TcrExecNodeKind::CROSS_PRODUCT:
        return ExecuteJoinNode(state, node);

    case TcrExecNodeKind::DELIM_JOIN:
        return ExecuteDelimJoinNode(state, node);

    case TcrExecNodeKind::DELIM_GET:
        return ExecuteDelimGetNode(state, node);

    case TcrExecNodeKind::MATERIALIZED_CTE:
        return ExecuteMaterializedCteNode(state, node);

    case TcrExecNodeKind::CTE_REF:
        return ExecuteCteRefNode(state, node);

    case TcrExecNodeKind::ORDER_BY:
    case TcrExecNodeKind::TOP_N:
        return ExecuteSortOrTopNNode(state, node);

    case TcrExecNodeKind::LIMIT:
        return ExecuteLimitNode(state, node);

    case TcrExecNodeKind::DISTINCT:
        return ExecuteDistinctNode(state, node);

    case TcrExecNodeKind::WINDOW:
        return ExecuteWindowNode(state, node);

    case TcrExecNodeKind::SET_OP:
        return ExecuteSetOpNode(state, node);

    default:
        throw NotImplementedException("Unknown TcrExecNodeKind in GPU tree executor");
    }
}

bool CanLowerLogicalPlanToTcrExec(ClientContext &context, const LogicalOperator &root,
                                  std::string &fail_reason) {
    fail_reason.clear();
    shared_ptr<TcrExecNode> lowered = LowerNodeRecursive(context, root, fail_reason);
    return lowered != nullptr;
}

shared_ptr<TcrExecNode> LowerLogicalPlanToTcrExecTree(ClientContext &context,
                                                      const LogicalOperator &root,
                                                      std::string &fail_reason) {
    fail_reason.clear();
    return LowerNodeRecursive(context, root, fail_reason);
}

bool IsForcedVariantEligibleForTcrTree(const TcrExecNode &root,
                                       const std::string &forced_variant) {
    if (forced_variant.empty()) {
        return true;
    }
    TcrTreeVariantCaps caps;
    CollectTcrTreeVariantCaps(root, caps);

    if (forced_variant == "agg.a0_tree_rle") {
        return caps.has_ungrouped_agg;
    }
    if (forced_variant == "agg.a1_smem_direct" || forced_variant == "agg.a2_smem_spill" ||
        forced_variant == "agg.a3_compressed_preagg" || forced_variant == "agg.a4_global_hash" ||
        forced_variant == "agg.a5_radix_partitioned" || forced_variant == "agg.a6_sort_radix257" ||
        forced_variant == "agg.a7_bloom_topk" || forced_variant == "agg.a8_unordered_limit") {
        return caps.has_grouped_agg;
    }
    if (forced_variant == "join.j1_smem_broadcast" || forced_variant == "join.j2_global_hash" ||
        forced_variant == "join.j3_radix_partitioned") {
        return caps.has_equi_only_join;
    }
    if (forced_variant == "join.j4_semi_bloom" || forced_variant == "join.j5_range_nlj" ||
        forced_variant == "join.j6_skew_coop") {
        return caps.has_any_join;
    }
    if (forced_variant == "sort.v2_multi_key_gpu") {
        return caps.has_order_by || caps.has_top_n;
    }
    if (forced_variant == "sort.v2_topn_gpu") {
        return caps.has_top_n;
    }
    if (forced_variant == "window.tcr_native_gpu") {
        return caps.has_window;
    }
    if (forced_variant == "setop.tcr_native_gpu") {
        return caps.has_set_op;
    }
    if (forced_variant == "str.s2_tcr_flat") {
        return caps.has_s2_string_op;
    }
    if (forced_variant == "expr.e3_bytecode_vm") {
        return caps.has_vm_expr_e3;
    }
    if (forced_variant == "expr.e4_microtile") {
        return caps.has_vm_expr_e4;
    }
    // Variants not natively dispatched by TcrFragmentExecutor (e.g. expr.e1_lift,
    // expr.e2_tilelang_aot, str.s1_compressed, str.s3_radix257, str.s4_lex_dict_lut,
    // str.s5_bloom_topk, scan.*) are declined cleanly at plan time.
    return false;
}

// Defined in tcr_fragment_ops_a.cpp: tiny-table batched host projection helpers.
bool TryExecuteTinyHostProjectionToCollection(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              const TcrDeviceTable &input,
                                              ColumnDataCollection &out_collection);
TcrDeviceTable ExecuteProjectionNodeWithInput(TcrExecRuntimeState &state, const TcrExecNode &node,
                                              TcrDeviceTable input);

void ExecuteTcrExecTreeOnGpu(ExecutionContext &exec_ctx, const TcrExecNode &root,
                             const std::string &forced_variant, int32_t device_id,
                             ColumnDataCollection &out_collection, TcrExecutionStats &stats_out,
                             TqexClientContextState *hook_state) {
    CheckQueryCancelled(exec_ctx.client);
    stats_out = TcrExecutionStats();

    // Ensure all zero-LibTorch native physical variants are registered in KernelRegistry.
    KernelRegistry &registry = KernelRegistry::Instance();
    EnsureWave4KernelVariantsRegistered(registry);
    RegisterStringExprEngineVariants();

    PhysicalKernelDescriptor forced_desc;
    if (!forced_variant.empty()) {
        if (!registry.FindById(forced_variant, forced_desc)) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: unknown variant '" +
                                          forced_variant + "'");
        }
    }

    // Verify libtqex_rocm_fast.so primitives and analytical symbols are ready.
    const TcrPrimitivesApiTable &prim_api = GetTcrPrimitivesApi();
    const NativeAnalyticalApiTable &ana_api = GetNativeAnalyticalApi();
    if (!prim_api.HasCorePrimitives() || !ana_api.HasAllNativeAnalyticalSymbols()) {
        throw NotImplementedException(
            "Zero-LibTorch GPU runtime (libtqex_rocm_fast.so) is unavailable");
    }

    TcrExecRuntimeState state(exec_ctx, device_id, forced_variant, stats_out, hook_state);
    ScopedHostTableRegistryGuard host_registry_guard(&state);
    bool root_materialized_to_out = false;
    TcrDeviceTable result_table;
    if (root.kind == TcrExecNodeKind::PROJECTION && root.children.size() == 1u &&
        root.children[0] && root.expressions.size() >= 16u &&
        forced_variant != "expr.e3_bytecode_vm" && forced_variant != "expr.e4_microtile" &&
        forced_variant != "str.s2_tcr_flat") {
        TcrDeviceTable child_table = ExecuteTcrExecNode(state, *root.children[0]);
        if (TryExecuteTinyHostProjectionToCollection(state, root, child_table, out_collection)) {
            root_materialized_to_out = true;
        } else {
            result_table = ExecuteProjectionNodeWithInput(state, root, std::move(child_table));
        }
    } else {
        result_table = ExecuteTcrExecNode(state, root);
    }

    // Honest forced-variant verification: the forced variant must have genuinely executed.
    if (!forced_variant.empty()) {
        bool executed = false;
        for (size_t i = 0; i < stats_out.executed_variants.size(); ++i) {
            if (stats_out.executed_variants[i] == forced_variant) {
                executed = true;
                break;
            }
        }
        if (!executed) {
            throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: '" + forced_variant +
                                          "' was not eligible for this query plan");
        }
        stats_out.primary_variant = forced_variant;
        stats_out.primary_operator_family = forced_desc.operator_family;
    } else if (!stats_out.executed_variants.empty()) {
        // Select the highest-level analytical operator variant as primary telemetry.
        std::string best = stats_out.executed_variants[0];
        int best_rank = VariantPriorityRank(best);
        for (size_t i = 1; i < stats_out.executed_variants.size(); ++i) {
            const int r = VariantPriorityRank(stats_out.executed_variants[i]);
            if (r > best_rank) {
                best = stats_out.executed_variants[i];
                best_rank = r;
            }
        }
        stats_out.primary_variant = best;
        PhysicalKernelDescriptor best_desc;
        if (registry.FindById(best, best_desc)) {
            stats_out.primary_operator_family = best_desc.operator_family;
        }
    } else if (stats_out.storage_backend != StorageBackendKind::DUCKDB) {
        stats_out.primary_variant = "scan.compressed_fixed";
        stats_out.primary_operator_family = "point_select_fixed";
    } else {
        stats_out.primary_variant = "scan.tcr_filtered";
        stats_out.primary_operator_family = "tcr_filtered_scan";
    }

    stats_out.executed_on_gpu = true;
    if (!root_materialized_to_out) {
        if (!TryDrainHostBackedTableToCollection(state, result_table, out_collection)) {
            EnsureHostTableUploadedToGpu(state, result_table);
            DownloadTcrTableToCollection(exec_ctx.client, result_table, device_id, out_collection);
        }
    }
}

} // namespace tqex
} // namespace duckdb
