// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
// Copyright 2026 TenzzaLab
// Plan-time static SEQ_SCAN filtered compressed-store eligibility analysis ([OWNER:PLANNER_LOWER]).
// Computes physical projection checks, bound pushed predicate checks, and deduplicated filter
// column indices once in planner/ (zero runtime AST inspection in executor/).
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12).
#pragma once

#include "plan/column_type.hpp"
#include "plan/exec_ir.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_compiler/condition_policy.hpp"
#include "planner/expr_program_lowerer.hpp"

#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace scan_filter_detail {

static const int kMaxScanTableFilterDepth = 8;

inline bool IsStoreScanColumnTypeEligible(const LogicalType &lt) {
    std::string coll;
    if (plan::HasNonBinaryVarcharCollationInType(lt, coll)) {
        return false;
    }
    const ColumnTypeInfo info = ResolveColumnType(lt);
    return info.ResidentLayout() != ResidentLayout::NONE;
}

inline bool IsPhysicalStoreColumnIndex(const ColumnIndex &ci) {
    return !ci.IsRowIdColumn() && !ci.IsVirtualColumn() && !ci.IsEmptyColumn() && !ci.HasChildren();
}

inline bool IsTableFilterNoOpOptionalStatic(const TableFilter &tf, int depth) {
    if (depth > kMaxScanTableFilterDepth) {
        return false;
    }
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER ||
        tf.filter_type == TableFilterType::DYNAMIC_FILTER) {
        return true;
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND ||
        tf.filter_type == TableFilterType::CONJUNCTION_OR) {
        const bool is_or = (tf.filter_type == TableFilterType::CONJUNCTION_OR);
        const vector<unique_ptr<TableFilter>> &ch =
            is_or ? tf.Cast<ConjunctionOrFilter>().child_filters
                  : tf.Cast<ConjunctionAndFilter>().child_filters;
        for (size_t i = 0u; i < ch.size(); ++i) {
            if (ch[i]) {
                const bool np = IsTableFilterNoOpOptionalStatic(*ch[i], depth + 1);
                if (is_or && np) return true;
                if (!is_or && !np) return false;
            }
        }
        return !is_or;
    }
    return false;
}

inline bool IsTableFilterGpuEligibleStatic(const TableFilter &tf, int depth) {
    if (depth > kMaxScanTableFilterDepth) {
        return false;
    }
    switch (tf.filter_type) {
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &cf = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < cf.child_filters.size(); ++i) {
            if (cf.child_filters[i] &&
                !IsTableFilterGpuEligibleStatic(*cf.child_filters[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const ConjunctionOrFilter &cf = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0u; i < cf.child_filters.size(); ++i) {
            if (cf.child_filters[i] &&
                !IsTableFilterGpuEligibleStatic(*cf.child_filters[i], depth + 1)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const ConstantFilter &cf = tf.Cast<ConstantFilter>();
        std::string coll;
        return !plan::HasNonBinaryVarcharCollationInType(cf.constant.type(), coll);
    }
    case TableFilterType::IN_FILTER: {
        const InFilter &inf = tf.Cast<InFilter>();
        std::string coll;
        for (size_t i = 0u; i < inf.values.size(); ++i) {
            if (plan::HasNonBinaryVarcharCollationInType(inf.values[i].type(), coll)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const ExpressionFilter &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr || ef.expr->IsVolatile() || ef.expr->HasSubquery()) {
            return false;
        }
        std::string coll;
        if (ExprProgramLowerer::HasNonBinaryVarcharCollation(*ef.expr, coll)) {
            return false;
        }
        std::unordered_set<uint64_t> db;
        std::unordered_set<idx_t> ri;
        bool bad = false;
        if (!ast_analysis::CollectExprRefsAst(*ef.expr, db, ri, bad) || bad || !db.empty()) {
            return false;
        }
        for (std::unordered_set<idx_t>::const_iterator it = ri.begin(); it != ri.end(); ++it) {
            if (*it != 0) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL:
    case TableFilterType::OPTIONAL_FILTER:
    case TableFilterType::DYNAMIC_FILTER:
        return true;
    default:
        return false;
    }
}

inline bool ResolveScanFilterColTypeStatic(const ExecNode &node,
                                           idx_t rel_col_idx,
                                           const ColumnIndex &ci,
                                           LogicalType &type_out) {
    const idx_t prim = ci.GetPrimaryIndex();
    if (!node.scan_returned_types.empty()) {
        if (prim >= node.scan_returned_types.size()) {
            return false;
        }
        type_out = node.scan_returned_types[prim];
        return true;
    }
    const bool use_proj =
        (node.table_function.projection_pushdown && !node.projection_ids.empty());
    if (use_proj) {
        for (size_t i = 0u; i < node.projection_ids.size() && i < node.output_types.size(); ++i) {
            if (node.projection_ids[i] == rel_col_idx) {
                type_out = node.output_types[i];
                return true;
            }
        }
        return false;
    }
    if (rel_col_idx < node.output_types.size()) {
        type_out = node.output_types[rel_col_idx];
        return true;
    }
    return false;
}

inline bool TableFilterNeedsActiveRowsStatic(const TableFilter &tf, int depth) {
    if (depth > kMaxScanTableFilterDepth) {
        return true;
    }
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER:
    case TableFilterType::DYNAMIC_FILTER:
    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL:
    case TableFilterType::CONSTANT_COMPARISON:
    case TableFilterType::IN_FILTER:
        return false;
    case TableFilterType::CONJUNCTION_AND: {
        const ConjunctionAndFilter &cf = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < cf.child_filters.size(); ++i) {
            if (cf.child_filters[i] &&
                TableFilterNeedsActiveRowsStatic(*cf.child_filters[i], depth + 1)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::CONJUNCTION_OR: {
        if (IsTableFilterNoOpOptionalStatic(tf, depth)) {
            return false;
        }
        const ConjunctionOrFilter &cf = tf.Cast<ConjunctionOrFilter>();
        for (size_t i = 0u; i < cf.child_filters.size(); ++i) {
            if (cf.child_filters[i] &&
                TableFilterNeedsActiveRowsStatic(*cf.child_filters[i], depth + 1)) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const ExpressionFilter &ef = tf.Cast<ExpressionFilter>();
        return !ef.expr || ef.expr->HasSubquery() || condition_policy::NeedsActiveRows(*ef.expr);
    }
    default:
        return true;
    }
}

inline bool ExprListNeedsActiveRowsStatic(const vector<unique_ptr<Expression>> &exprs) {
    for (size_t i = 0u; i < exprs.size(); ++i) {
        if (!exprs[i] || exprs[i]->HasSubquery() || condition_policy::NeedsActiveRows(*exprs[i])) {
            return true;
        }
    }
    return false;
}

inline bool ScanFiltersNeedActiveRowsStatic(const ExecNode &node) {
    if (node.table_filters && !node.table_filters->filters.empty()) {
        for (map<idx_t, unique_ptr<TableFilter>>::const_iterator it =
                 node.table_filters->filters.begin();
             it != node.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptionalStatic(*it->second, 0)) {
                continue;
            }
            if (TableFilterNeedsActiveRowsStatic(*it->second, 0)) {
                return true;
            }
        }
    }
    return ExprListNeedsActiveRowsStatic(node.expressions);
}

inline void PopulateFilterLoweringEligibility(const ExecNode &node, FilterLoweringDesc &desc) {
    desc = FilterLoweringDesc();
    if (node.kind != ExecNodeKind::FILTER) {
        return;
    }
    desc.populated = true;
    desc.predicates_need_active_rows = ExprListNeedsActiveRowsStatic(node.expressions);
}

inline void PopulateScanFilterEligibility(const ExecNode &node, ScanLoweringDesc &desc) {
    desc.has_bound_pushed_predicates = false;
    desc.scan_filters_gpu_eligible = false;
    desc.has_virtual_or_rowid_filter = false;
    desc.scan_filters_need_active_rows = true;
    desc.filter_column_ids.clear();

    if (!desc.populated) {
        return;
    }
    if (!desc.has_scan_filters) {
        desc.scan_filters_need_active_rows = false;
        return;
    }
    desc.scan_filters_need_active_rows = ScanFiltersNeedActiveRowsStatic(node);

    const size_t n_out = node.output_bindings.size();
    const bool use_proj =
        (node.table_function.projection_pushdown && !node.projection_ids.empty());

    bool outputs_ok =
        desc.has_outputs && !desc.has_non_rowid_virtual_output &&
        node.output_types.size() == n_out;
    for (size_t i = 0u; outputs_ok && i < n_out; ++i) {
        const idx_t rel = use_proj ? node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel >= node.column_ids.size()) {
            outputs_ok = false;
            break;
        }
        const ColumnIndex &ci = node.column_ids[rel];
        const bool col_idx_ok =
            IsPhysicalStoreColumnIndex(ci) || (ci.IsRowIdColumn() && !ci.HasChildren());
        if (!col_idx_ok || !IsStoreScanColumnTypeEligible(node.output_types[i])) {
            outputs_ok = false;
        }
    }

    std::unordered_set<idx_t> seen_filter_prim;
    auto record_filter_col = [&](const ColumnIndex &ci) {
        if (seen_filter_prim.insert(ci.GetPrimaryIndex()).second) {
            desc.filter_column_ids.push_back(ci);
        }
    };

    bool filters_ok = true;
    size_t bound_pred_count = 0u;

    if (node.table_filters && !node.table_filters->filters.empty()) {
        for (map<idx_t, unique_ptr<TableFilter>>::const_iterator it =
                 node.table_filters->filters.begin();
             it != node.table_filters->filters.end(); ++it) {
            if (!it->second || IsTableFilterNoOpOptionalStatic(*it->second, 0)) {
                continue;
            }
            if (!IsTableFilterGpuEligibleStatic(*it->second, 0)) {
                filters_ok = false;
                break;
            }
            if (it->first >= node.column_ids.size()) {
                desc.has_virtual_or_rowid_filter = true;
                filters_ok = false;
                break;
            }
            const ColumnIndex &ci = node.column_ids[it->first];
            if (!IsPhysicalStoreColumnIndex(ci)) {
                desc.has_virtual_or_rowid_filter = true;
                filters_ok = false;
                break;
            }
            LogicalType col_type(LogicalTypeId::INVALID);
            if (!ResolveScanFilterColTypeStatic(node, it->first, ci, col_type) ||
                !IsStoreScanColumnTypeEligible(col_type)) {
                filters_ok = false;
                break;
            }
            record_filter_col(ci);
            ++bound_pred_count;
        }
    }

    if (filters_ok && !node.expressions.empty()) {
        std::unordered_set<uint64_t> db;
        std::unordered_set<idx_t> ri;
        bool bad = false;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i] || node.expressions[i]->IsVolatile() ||
                node.expressions[i]->HasSubquery() ||
                node.expressions[i]->return_type.id() != LogicalTypeId::BOOLEAN) {
                filters_ok = false;
                break;
            }
            std::string coll;
            if (ExprProgramLowerer::HasNonBinaryVarcharCollation(*node.expressions[i], coll)) {
                filters_ok = false;
                break;
            }
            if (!ast_analysis::CollectExprRefsAst(*node.expressions[i], db, ri, bad) || bad ||
                !db.empty()) {
                filters_ok = false;
                break;
            }
            ++bound_pred_count;
        }

        if (filters_ok) {
            for (std::unordered_set<idx_t>::const_iterator it = ri.begin(); it != ri.end(); ++it) {
                if (!node.table_function.projection_pushdown) {
                    if (*it >= node.scan_returned_types.size()) {
                        desc.has_virtual_or_rowid_filter = true;
                        filters_ok = false;
                        break;
                    }
                    if (!IsStoreScanColumnTypeEligible(node.scan_returned_types[*it])) {
                        filters_ok = false;
                        break;
                    }
                    record_filter_col(ColumnIndex(*it));
                } else {
                    const idx_t rel =
                        node.projection_ids.empty()
                            ? *it
                            : (*it < node.projection_ids.size() ? node.projection_ids[*it]
                                                                : node.column_ids.size());
                    if (rel >= node.column_ids.size()) {
                        desc.has_virtual_or_rowid_filter = true;
                        filters_ok = false;
                        break;
                    }
                    const ColumnIndex &ci = node.column_ids[rel];
                    if (!IsPhysicalStoreColumnIndex(ci)) {
                        desc.has_virtual_or_rowid_filter = true;
                        filters_ok = false;
                        break;
                    }
                    LogicalType col_type(LogicalTypeId::INVALID);
                    if (!ResolveScanFilterColTypeStatic(node, rel, ci, col_type) ||
                        !IsStoreScanColumnTypeEligible(col_type)) {
                        filters_ok = false;
                        break;
                    }
                    record_filter_col(ci);
                }
            }
        }
    }

    desc.has_bound_pushed_predicates =
        (bound_pred_count > 0u && !desc.filter_column_ids.empty());
    desc.scan_filters_gpu_eligible = (outputs_ok && filters_ok);
    if (!desc.scan_filters_gpu_eligible || !desc.has_bound_pushed_predicates ||
        desc.has_virtual_or_rowid_filter) {
        desc.filter_column_ids.clear();
    }
}

} // namespace scan_filter_detail
} // namespace tenzza
} // namespace duckdb
