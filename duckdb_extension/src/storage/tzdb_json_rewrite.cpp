// SPDX-License-Identifier: Apache-2.0
// Optimizer pass that rewrites DuckDB JSON extraction expressions (`->>`, `json_extract_string`,
// and safe numeric casts) on companion `.tzdb` tables with a JSON subcolumn catalog into direct
// physical `.tzdb` subcolumn projections and storage filters.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_json_rewrite.hpp"

#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_json_codec.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/aggregate_function_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

std::string ToLowerStr(const std::string &s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        char ch = s[i];
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
        out[i] = ch;
    }
    return out;
}

bool IsJsonExtractStringFunc(const std::string &name) {
    const std::string low = ToLowerStr(name);
    return low == "json_extract_string" || low == "->>";
}

uint32_t DecimalDigitCountNonNeg(int64_t v) {
    if (v < 0) return 0u;
    uint64_t u = static_cast<uint64_t>(v);
    uint32_t d = 1u;
    while (u >= 10ULL) {
        u /= 10ULL;
        ++d;
    }
    return d;
}

// Proves via .tzdb RG ZoneMaps that every non-null INT64 in physical column `phys_col`
// is non-negative and shares an identical base-10 decimal digit count, which implies
// string lexicographical order == signed 64-bit integer order.
bool ProveFixedDigitNonNegInt64(const TzdbTableHandle &tz, uint32_t phys_col) {
    if (phys_col >= tz.num_cols() || tz.col_schema(phys_col).logical_type != TZDB_TYPE_INT64) {
        return false;
    }
    bool have_any = false;
    int64_t global_min = std::numeric_limits<int64_t>::max();
    int64_t global_max = std::numeric_limits<int64_t>::min();
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(phys_col, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
            cd.zone_map.null_count >= cd.row_count) {
            continue;
        }
        if (!cd.zone_map.has_min_max || cd.zone_map.is_floating || cd.zone_map.is_unsigned) {
            return false;
        }
        if (cd.zone_map.min_i64 < 0LL) {
            return false;
        }
        if (!have_any || cd.zone_map.min_i64 < global_min) global_min = cd.zone_map.min_i64;
        if (!have_any || cd.zone_map.max_i64 > global_max) global_max = cd.zone_map.max_i64;
        have_any = true;
    }
    if (!have_any || global_min < 0LL || global_max < global_min) {
        return false;
    }
    return DecimalDigitCountNonNeg(global_min) == DecimalDigitCountNonNeg(global_max);
}

// Checks whether a promoted subcolumn `subcol_idx` is 100% represented in its primary
// physical column for `json_extract_string` semantics (where JSON null == SQL NULL).
bool IsSubcolSafeForExtractString(const TzdbTableHandle &tz, uint32_t subcol_idx,
                                  uint8_t &out_primary_type) {
    const auto &subs = tz.json_subcols();
    if (subcol_idx >= subs.size()) {
        return false;
    }
    const auto &sc = subs[subcol_idx];
    if (sc.primary_phys_col_idx >= tz.num_cols()) {
        return false;
    }
    const uint8_t ptype = tz.col_schema(sc.primary_phys_col_idx).logical_type;
    uint32_t allowed = TZDB_JSON_TMASK_NULL;
    if (ptype == TZDB_TYPE_VARCHAR) {
        allowed |= TZDB_JSON_TMASK_STRING;
    } else if (ptype == TZDB_TYPE_INT64) {
        allowed |= TZDB_JSON_TMASK_INT64;
    } else if (ptype == TZDB_TYPE_DOUBLE) {
        allowed |= TZDB_JSON_TMASK_DOUBLE;
    } else if (ptype == TZDB_TYPE_BOOL) {
        allowed |= TZDB_JSON_TMASK_BOOL;
    } else {
        return false;
    }
    if (!tz.IsJsonSubcolMonomorphic(subcol_idx, allowed)) {
        return false;
    }
    out_primary_type = ptype;
    return true;
}

// Matches `json_extract_string(<target_ref>, '<constant_path>')` where `<target_ref>` is either:
//   - a BoundColumnRefExpression matching (table_idx, json_slot) (when match_colref == true), OR
//   - a BoundReferenceExpression(0) inside a TableFilter ExpressionFilter (when match_colref == false).
bool MatchJsonExtractString(const Expression &expr, bool match_colref, idx_t target_table_idx,
                            idx_t target_col_slot, std::string &out_canonical_path) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    if (!IsJsonExtractStringFunc(fn.function.name) || fn.children.size() != 2u || !fn.children[0] ||
        !fn.children[1]) {
        return false;
    }
    if (match_colref) {
        if (fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const auto &cr = fn.children[0]->Cast<BoundColumnRefExpression>();
        if (cr.binding.table_index != target_table_idx ||
            cr.binding.column_index != target_col_slot) {
            return false;
        }
    } else {
        if (fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_REF) {
            return false;
        }
        const auto &br = fn.children[0]->Cast<BoundReferenceExpression>();
        if (br.index != 0u) {
            return false;
        }
    }
    if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &cval = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (cval.IsNull() || cval.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    std::vector<std::string> segs;
    return NormalizeSimpleJsonPath(StringValue::Get(cval), out_canonical_path, segs);
}

// Attempts to match a scalar expression referencing `BoundReferenceExpression(0)` (inside a
// TableFilter ExpressionFilter) to a promoted physical column + optional target cast type.
struct MatchedFilterSubject {
    uint32_t phys_col_idx;
    uint8_t primary_type;
    LogicalType expr_type;
    bool direct_cast_match;

    MatchedFilterSubject()
        : phys_col_idx(TZDB_JSON_NO_PHYS_COL),
          primary_type(TZDB_TYPE_VARCHAR),
          expr_type(LogicalType::VARCHAR),
          direct_cast_match(false) {}
};

bool MatchFilterJsonSubject(const Expression &expr, const TzdbTableHandle &tz,
                            uint32_t logical_json_col, MatchedFilterSubject &out) {
    // Direct `CAST(j->>'$.p' AS BIGINT/DOUBLE/BOOLEAN)`
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast_ex = expr.Cast<BoundCastExpression>();
        std::string cpath;
        if (cast_ex.child &&
            MatchJsonExtractString(*cast_ex.child, false, 0u, 0u, cpath)) {
            uint32_t sub_idx = 0u;
            uint8_t ptype = 0u;
            if (tz.FindJsonSubcol(logical_json_col, cpath, sub_idx) &&
                IsSubcolSafeForExtractString(tz, sub_idx, ptype)) {
                const uint32_t pcol = tz.json_subcols()[sub_idx].primary_phys_col_idx;
                if ((ptype == TZDB_TYPE_INT64 &&
                     cast_ex.return_type.id() == LogicalTypeId::BIGINT) ||
                    (ptype == TZDB_TYPE_DOUBLE &&
                     cast_ex.return_type.id() == LogicalTypeId::DOUBLE) ||
                    (ptype == TZDB_TYPE_BOOL &&
                     cast_ex.return_type.id() == LogicalTypeId::BOOLEAN) ||
                    (ptype == TZDB_TYPE_VARCHAR &&
                     cast_ex.return_type.id() == LogicalTypeId::VARCHAR)) {
                    out.phys_col_idx = pcol;
                    out.primary_type = ptype;
                    out.expr_type = cast_ex.return_type;
                    out.direct_cast_match = true;
                    return true;
                }
            }
        }
        return false;
    }

    // Direct `j->>'$.p'` (VARCHAR)
    std::string cpath;
    if (MatchJsonExtractString(expr, false, 0u, 0u, cpath)) {
        uint32_t sub_idx = 0u;
        uint8_t ptype = 0u;
        if (tz.FindJsonSubcol(logical_json_col, cpath, sub_idx) &&
            IsSubcolSafeForExtractString(tz, sub_idx, ptype) && ptype == TZDB_TYPE_VARCHAR) {
            out.phys_col_idx = tz.json_subcols()[sub_idx].primary_phys_col_idx;
            out.primary_type = ptype;
            out.expr_type = LogicalType::VARCHAR;
            out.direct_cast_match = true;
            return true;
        }
    }
    return false;
}

ExpressionType FlipComparison(ExpressionType t) {
    switch (t) {
    case ExpressionType::COMPARE_LESSTHAN:
        return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN:
        return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
        return t;
    default:
        return ExpressionType::INVALID;
    }
}

void AddTableFilterToMap(std::map<uint32_t, unique_ptr<TableFilter>> &out_map, uint32_t phys_col,
                         unique_ptr<TableFilter> filt) {
    auto it = out_map.find(phys_col);
    if (it == out_map.end()) {
        out_map.emplace(phys_col, std::move(filt));
        return;
    }
    if (it->second->filter_type == TableFilterType::CONJUNCTION_AND) {
        it->second->Cast<ConjunctionAndFilter>().child_filters.push_back(std::move(filt));
    } else {
        auto conj = make_uniq<ConjunctionAndFilter>();
        conj->child_filters.push_back(std::move(it->second));
        conj->child_filters.push_back(std::move(filt));
        it->second = std::move(conj);
    }
}

bool RewriteJsonFilterExpr(const Expression &expr, const TzdbTableHandle &tz,
                           uint32_t logical_json_col,
                           std::map<uint32_t, unique_ptr<TableFilter>> &out_filters) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
        const auto &conj = expr.Cast<BoundConjunctionExpression>();
        if (conj.type != ExpressionType::CONJUNCTION_AND) {
            return false;
        }
        for (size_t i = 0; i < conj.children.size(); ++i) {
            if (!conj.children[i] ||
                !RewriteJsonFilterExpr(*conj.children[i], tz, logical_json_col, out_filters)) {
                return false;
            }
        }
        return !conj.children.empty();
    }

    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) return false;
        MatchedFilterSubject subj;
        ExpressionType cmp_type = cmp.type;
        const BoundConstantExpression *cst = nullptr;

        if (MatchFilterJsonSubject(*cmp.left, tz, logical_json_col, subj) &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            cst = &cmp.right->Cast<BoundConstantExpression>();
        } else if (MatchFilterJsonSubject(*cmp.right, tz, logical_json_col, subj) &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            cst = &cmp.left->Cast<BoundConstantExpression>();
            cmp_type = FlipComparison(cmp_type);
        } else {
            return false;
        }
        if (cmp_type != ExpressionType::COMPARE_EQUAL &&
            cmp_type != ExpressionType::COMPARE_NOTEQUAL &&
            cmp_type != ExpressionType::COMPARE_LESSTHAN &&
            cmp_type != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            cmp_type != ExpressionType::COMPARE_GREATERTHAN &&
            cmp_type != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
            return false;
        }
        if (!cst || cst->value.IsNull() || cst->value.type() != subj.expr_type) {
            return false;
        }
        AddTableFilterToMap(out_filters, subj.phys_col_idx,
                            make_uniq<ConstantFilter>(cmp_type, cst->value));
        return true;
    }

    if (expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = expr.Cast<BoundOperatorExpression>();
        if (op.type == ExpressionType::OPERATOR_IS_NULL && op.children.size() == 1u &&
            op.children[0]) {
            MatchedFilterSubject subj;
            if (!MatchFilterJsonSubject(*op.children[0], tz, logical_json_col, subj)) {
                return false;
            }
            AddTableFilterToMap(out_filters, subj.phys_col_idx, make_uniq<IsNullFilter>());
            return true;
        }
        if (op.type == ExpressionType::OPERATOR_IS_NOT_NULL && op.children.size() == 1u &&
            op.children[0]) {
            MatchedFilterSubject subj;
            if (!MatchFilterJsonSubject(*op.children[0], tz, logical_json_col, subj)) {
                return false;
            }
            AddTableFilterToMap(out_filters, subj.phys_col_idx, make_uniq<IsNotNullFilter>());
            return true;
        }
        if (op.type == ExpressionType::COMPARE_IN && op.children.size() >= 2u && op.children[0]) {
            MatchedFilterSubject subj;
            if (!MatchFilterJsonSubject(*op.children[0], tz, logical_json_col, subj)) {
                return false;
            }
            vector<Value> vals;
            vals.reserve(op.children.size() - 1u);
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return false;
                }
                const Value &v = op.children[i]->Cast<BoundConstantExpression>().value;
                if (v.IsNull() || v.type() != subj.expr_type) {
                    return false;
                }
                vals.push_back(v);
            }
            AddTableFilterToMap(out_filters, subj.phys_col_idx, make_uniq<InFilter>(std::move(vals)));
            return true;
        }
    }

    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>();
        const std::string fname = ToLowerStr(fn.function.name);
        if ((fname == "list_contains" || fname == "array_contains" || fname == "contains") &&
            fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
            fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            fn.children[0]->return_type.id() == LogicalTypeId::LIST) {
            MatchedFilterSubject subj;
            if (!MatchFilterJsonSubject(*fn.children[1], tz, logical_json_col, subj)) {
                return false;
            }
            const Value &list_val = fn.children[0]->Cast<BoundConstantExpression>().value;
            if (list_val.IsNull()) {
                return false;
            }
            const auto &elems = ListValue::GetChildren(list_val);
            if (elems.empty()) {
                return false;
            }
            vector<Value> vals;
            vals.reserve(elems.size());
            for (size_t i = 0; i < elems.size(); ++i) {
                if (elems[i].IsNull() || elems[i].type() != subj.expr_type) {
                    return false;
                }
                vals.push_back(elems[i]);
            }
            AddTableFilterToMap(out_filters, subj.phys_col_idx, make_uniq<InFilter>(std::move(vals)));
            return true;
        }
    }

    return false;
}

bool RewriteJsonTableFilter(const TableFilter &tf, const TzdbTableHandle &tz,
                            uint32_t logical_json_col,
                            std::map<uint32_t, unique_ptr<TableFilter>> &out_filters) {
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        if (!opt.child_filter) return true;
        return RewriteJsonTableFilter(*opt.child_filter, tz, logical_json_col, out_filters);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] ||
                !RewriteJsonTableFilter(*conj.child_filters[i], tz, logical_json_col,
                                        out_filters)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const auto &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr) return false;
        return RewriteJsonFilterExpr(*ef.expr, tz, logical_json_col, out_filters);
    }
    case TableFilterType::IS_NOT_NULL:
        // Only safe if the JSON column has no SQL NULL rows; fail closed to avoid semantic drift.
        return false;
    default:
        return false;
    }
}

inline uint64_t MakeBindingKey(idx_t table_idx, idx_t col_idx) {
    return (static_cast<uint64_t>(table_idx) << 32u) |
           static_cast<uint64_t>(col_idx & 0xFFFFFFFFULL);
}

// Matches `json_extract_string(BoundColumnRef(b), '<constant_path>')` where `b` is in `json_bindings`.
bool MatchJsonExtractStringFromBindings(
    const Expression &expr, const std::unordered_map<uint64_t, uint32_t> &json_bindings,
    idx_t &out_table_idx, uint32_t &out_lcol, std::string &out_canonical_path) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    if (!IsJsonExtractStringFunc(fn.function.name) || fn.children.size() != 2u || !fn.children[0] ||
        !fn.children[1]) {
        return false;
    }
    if (fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    const auto &cr = fn.children[0]->Cast<BoundColumnRefExpression>();
    auto bit = json_bindings.find(MakeBindingKey(cr.binding.table_index, cr.binding.column_index));
    if (bit == json_bindings.end()) {
        return false;
    }
    if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &cval = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (cval.IsNull() || cval.type().id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    std::vector<std::string> segs;
    if (!NormalizeSimpleJsonPath(StringValue::Get(cval), out_canonical_path, segs)) {
        return false;
    }
    out_table_idx = cr.binding.table_index;
    out_lcol = bit->second;
    return true;
}

struct PassthroughProjInfo {
    LogicalProjection *proj;
    // dead_slot -> source table_index supplying the JSON binding
    std::map<idx_t, idx_t> dead_slot_to_src_table;

    PassthroughProjInfo() : proj(nullptr) {}
};

void CollectPassthroughJsonAliases(
    LogicalOperator &op, const LogicalOperator *parent,
    std::unordered_map<uint64_t, uint32_t> &json_bindings,
    std::vector<PassthroughProjInfo> &out_projs,
    std::unordered_map<const LogicalOperator *, std::unordered_set<idx_t>> &skip_slots) {
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            CollectPassthroughJsonAliases(*op.children[i], &op, json_bindings, out_projs,
                                          skip_slots);
        }
    }
    if (op.type != LogicalOperatorType::LOGICAL_PROJECTION || !parent) {
        return;
    }
    // Only allow passthrough through projections whose immediate parent explicitly names
    // consumed expressions (e.g., DuckDB CSE projections feeding another projection/filter/agg).
    if (parent->type != LogicalOperatorType::LOGICAL_PROJECTION &&
        parent->type != LogicalOperatorType::LOGICAL_FILTER &&
        parent->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return;
    }
    auto &proj = op.Cast<LogicalProjection>();
    PassthroughProjInfo info;
    info.proj = &proj;
    for (size_t s = 0; s < proj.expressions.size(); ++s) {
        const auto &e = proj.expressions[s];
        if (!e || e->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        const auto &cr = e->Cast<BoundColumnRefExpression>();
        auto bit =
            json_bindings.find(MakeBindingKey(cr.binding.table_index, cr.binding.column_index));
        if (bit == json_bindings.end()) {
            continue;
        }
        json_bindings[MakeBindingKey(proj.table_index, s)] = bit->second;
        skip_slots[&proj].insert(s);
        info.dead_slot_to_src_table[s] = cr.binding.table_index;
    }
    if (!info.dead_slot_to_src_table.empty()) {
        out_projs.push_back(std::move(info));
    }
}

struct JsonScanAnalysis {
    bool safe;
    std::set<uint32_t> needed_phys_cols;
    std::unordered_map<idx_t, std::set<uint32_t>> needed_phys_by_table;

    JsonScanAnalysis() : safe(true) {}
};

void InspectExpressionForJsonScan(const Expression &expr,
                                  const std::unordered_map<uint64_t, uint32_t> &json_bindings,
                                  const TzdbTableHandle &tz, JsonScanAnalysis &analysis) {
    if (!analysis.safe) {
        return;
    }
    // Check CAST(json_extract_string(col_ref, '$.p') AS T)
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast_ex = expr.Cast<BoundCastExpression>();
        if (cast_ex.child) {
            idx_t ref_tidx = 0u;
            uint32_t lcol = 0u;
            std::string cpath;
            if (MatchJsonExtractStringFromBindings(*cast_ex.child, json_bindings, ref_tidx, lcol,
                                                   cpath)) {
                uint32_t sub_idx = 0u;
                uint8_t ptype = 0u;
                if (!tz.FindJsonSubcol(lcol, cpath, sub_idx) ||
                    !IsSubcolSafeForExtractString(tz, sub_idx, ptype)) {
                    analysis.safe = false;
                    return;
                }
                const uint32_t pcol = tz.json_subcols()[sub_idx].primary_phys_col_idx;
                analysis.needed_phys_cols.insert(pcol);
                analysis.needed_phys_by_table[ref_tidx].insert(pcol);
                return;
            }
        }
    }

    // Check plain json_extract_string(col_ref, '$.p')
    {
        idx_t ref_tidx = 0u;
        uint32_t lcol = 0u;
        std::string cpath;
        if (MatchJsonExtractStringFromBindings(expr, json_bindings, ref_tidx, lcol, cpath)) {
            uint32_t sub_idx = 0u;
            uint8_t ptype = 0u;
            if (!tz.FindJsonSubcol(lcol, cpath, sub_idx) ||
                !IsSubcolSafeForExtractString(tz, sub_idx, ptype)) {
                analysis.safe = false;
                return;
            }
            const uint32_t pcol = tz.json_subcols()[sub_idx].primary_phys_col_idx;
            analysis.needed_phys_cols.insert(pcol);
            analysis.needed_phys_by_table[ref_tidx].insert(pcol);
            return;
        }
    }

    // Any raw unrewritten reference to a JSON binding fails closed to logical reconstruction!
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        if (json_bindings.find(MakeBindingKey(cr.binding.table_index, cr.binding.column_index)) !=
            json_bindings.end()) {
            analysis.safe = false;
            return;
        }
    }

    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        InspectExpressionForJsonScan(child, json_bindings, tz, analysis);
    });
}

void InspectPlanForJsonScan(
    const LogicalOperator &op, const LogicalGet *target_get,
    const std::unordered_map<uint64_t, uint32_t> &json_bindings,
    const std::unordered_map<const LogicalOperator *, std::unordered_set<idx_t>> &skip_slots,
    const TzdbTableHandle &tz, JsonScanAnalysis &analysis) {
    if (!analysis.safe) return;
    if (&op != target_get) {
        auto sit = skip_slots.find(&op);
        if (sit != skip_slots.end() && op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
            const auto &proj = op.Cast<LogicalProjection>();
            for (size_t s = 0; s < proj.expressions.size(); ++s) {
                if (sit->second.count(s)) continue;
                if (proj.expressions[s]) {
                    InspectExpressionForJsonScan(*proj.expressions[s], json_bindings, tz, analysis);
                }
            }
        } else {
            LogicalOperatorVisitor::EnumerateExpressions(
                const_cast<LogicalOperator &>(op), [&](unique_ptr<Expression> *expr) {
                    if (expr && *expr) {
                        InspectExpressionForJsonScan(**expr, json_bindings, tz, analysis);
                    }
                });
        }
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            InspectPlanForJsonScan(*op.children[i], target_get, json_bindings, skip_slots, tz,
                                   analysis);
        }
    }
}

void RewriteExpressionForJsonScan(
    ClientContext &ctx, unique_ptr<Expression> &expr, idx_t get_table_idx,
    const std::unordered_map<uint64_t, uint32_t> &json_bindings,
    const std::unordered_map<idx_t, idx_t> &old_get_slot_to_new_slot,
    const std::unordered_map<idx_t, std::unordered_map<uint32_t, idx_t>> &table_phys_to_slot,
    const TzdbTableHandle &tz) {
    if (!expr) return;

    // 1. Direct `CAST(json_extract_string(j, '$.p') AS T)` matching native physical type T.
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        auto &cast_ex = expr->Cast<BoundCastExpression>();
        if (cast_ex.child) {
            idx_t ref_tidx = 0u;
            uint32_t lcol = 0u;
            std::string cpath;
            if (MatchJsonExtractStringFromBindings(*cast_ex.child, json_bindings, ref_tidx, lcol,
                                                   cpath)) {
                uint32_t sub_idx = 0u;
                uint8_t ptype = 0u;
                if (tz.FindJsonSubcol(lcol, cpath, sub_idx) &&
                    IsSubcolSafeForExtractString(tz, sub_idx, ptype)) {
                    const uint32_t pcol = tz.json_subcols()[sub_idx].primary_phys_col_idx;
                    const idx_t new_slot = table_phys_to_slot.at(ref_tidx).at(pcol);
                    const LogicalType &pduck = tz.duckdb_types()[pcol];
                    if (cast_ex.return_type == pduck) {
                        auto repl = make_uniq<BoundColumnRefExpression>(
                            expr->alias, pduck, ColumnBinding(ref_tidx, new_slot));
                        expr = std::move(repl);
                        return;
                    }
                    auto base_ref = make_uniq<BoundColumnRefExpression>(
                        pduck, ColumnBinding(ref_tidx, new_slot));
                    if (pduck.id() == LogicalTypeId::VARCHAR) {
                        cast_ex.child = std::move(base_ref);
                    } else {
                        cast_ex.child = BoundCastExpression::AddCastToType(ctx, std::move(base_ref),
                                                                           LogicalType::VARCHAR);
                    }
                    return;
                }
            }
        }
    }

    // 2. Direct `json_extract_string(j, '$.p')`
    {
        idx_t ref_tidx = 0u;
        uint32_t lcol = 0u;
        std::string cpath;
        if (MatchJsonExtractStringFromBindings(*expr, json_bindings, ref_tidx, lcol, cpath)) {
            uint32_t sub_idx = 0u;
            uint8_t ptype = 0u;
            if (tz.FindJsonSubcol(lcol, cpath, sub_idx) &&
                IsSubcolSafeForExtractString(tz, sub_idx, ptype)) {
                const uint32_t pcol = tz.json_subcols()[sub_idx].primary_phys_col_idx;
                const idx_t new_slot = table_phys_to_slot.at(ref_tidx).at(pcol);
                const LogicalType &pduck = tz.duckdb_types()[pcol];
                const string orig_alias = expr->alias;
                auto base_ref = make_uniq<BoundColumnRefExpression>(
                    orig_alias, pduck, ColumnBinding(ref_tidx, new_slot));
                if (pduck.id() == LogicalTypeId::VARCHAR) {
                    expr = std::move(base_ref);
                } else {
                    expr = BoundCastExpression::AddCastToType(ctx, std::move(base_ref),
                                                              LogicalType::VARCHAR);
                    expr->alias = orig_alias;
                }
                return;
            }
        }
    }

    // 3. Remap passthrough non-JSON column refs on `get_table_idx`.
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        auto &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.binding.table_index == get_table_idx) {
            auto sit = old_get_slot_to_new_slot.find(cr.binding.column_index);
            if (sit != old_get_slot_to_new_slot.end()) {
                cr.binding.column_index = sit->second;
            }
        }
        return;
    }

    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
        RewriteExpressionForJsonScan(ctx, child, get_table_idx, json_bindings,
                                     old_get_slot_to_new_slot, table_phys_to_slot, tz);
    });
}

void RewritePlanForJsonScan(
    ClientContext &ctx, LogicalOperator &op, const LogicalGet *target_get,
    const std::unordered_set<const LogicalOperator *> &already_rewritten_ops, idx_t get_table_idx,
    const std::unordered_map<uint64_t, uint32_t> &json_bindings,
    const std::unordered_map<idx_t, idx_t> &old_get_slot_to_new_slot,
    const std::unordered_map<idx_t, std::unordered_map<uint32_t, idx_t>> &table_phys_to_slot,
    const TzdbTableHandle &tz) {
    if (&op != target_get && already_rewritten_ops.find(&op) == already_rewritten_ops.end()) {
        LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr) {
            if (expr) {
                RewriteExpressionForJsonScan(ctx, *expr, get_table_idx, json_bindings,
                                             old_get_slot_to_new_slot, table_phys_to_slot, tz);
            }
        });
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            RewritePlanForJsonScan(ctx, *op.children[i], target_get, already_rewritten_ops,
                                   get_table_idx, json_bindings, old_get_slot_to_new_slot,
                                   table_phys_to_slot, tz);
        }
    }
}

// Rewrites `CAST(MIN/MAX(CAST(int64_col AS VARCHAR)) AS BIGINT)` directly to `MIN/MAX(int64_col)`
// ONLY when .tzdb ZoneMaps prove all non-null values in `int64_col` are non-negative with
// identical decimal digit width (making string lexicographical order == integer order).
// Supports 0, 1, or 2 intermediate LogicalProjection operators between `agg` and `LogicalGet`
// (covering direct scan aggregates as well as DuckDB CSE projection chains).
void TryPromoteSameDigitIntMinMax(ClientContext &ctx, LogicalOperator &op, idx_t get_table_idx,
                                  const std::unordered_map<idx_t, uint32_t> &slot_to_phys,
                                  const TzdbTableHandle &tz) {
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            TryPromoteSameDigitIntMinMax(ctx, *op.children[i], get_table_idx, slot_to_phys, tz);
        }
    }
    if (op.type != LogicalOperatorType::LOGICAL_PROJECTION || op.children.size() != 1u ||
        !op.children[0] ||
        op.children[0]->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return;
    }
    auto &upper_proj = op.Cast<LogicalProjection>();
    auto &agg = op.children[0]->Cast<LogicalAggregate>();
    if (agg.children.size() != 1u || !agg.children[0]) {
        return;
    }

    // Walk up to 2 intermediate LogicalProjection nodes below `agg` down to `LogicalGet`.
    std::vector<LogicalProjection *> projs; // projs[0] = closest to agg, projs.back() = closest to get
    LogicalOperator *cursor = agg.children[0].get();
    while (cursor && cursor->type == LogicalOperatorType::LOGICAL_PROJECTION && projs.size() < 2u) {
        projs.push_back(&cursor->Cast<LogicalProjection>());
        if (cursor->children.size() != 1u) {
            return;
        }
        cursor = cursor->children[0].get();
    }
    if (!cursor || cursor->type != LogicalOperatorType::LOGICAL_GET) {
        return;
    }
    const auto &base_get = cursor->Cast<LogicalGet>();
    if (base_get.table_index != get_table_idx) {
        return;
    }

    // Helper: match `CAST(BoundColumnRef(get_table_idx, gslot) AS VARCHAR)` where `gslot` is proven
    // fixed-digit non-negative INT64.
    auto match_cast_int64_to_varchar = [&](const Expression &e, idx_t &out_gslot) -> bool {
        if (e.GetExpressionClass() != ExpressionClass::BOUND_CAST ||
            e.return_type.id() != LogicalTypeId::VARCHAR) {
            return false;
        }
        const auto &ce = e.Cast<BoundCastExpression>();
        if (!ce.child || ce.child->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const auto &cr = ce.child->Cast<BoundColumnRefExpression>();
        if (cr.binding.table_index != get_table_idx ||
            cr.return_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        auto pit = slot_to_phys.find(cr.binding.column_index);
        if (pit == slot_to_phys.end()) return false;
        if (!ProveFixedDigitNonNegInt64(tz, pit->second)) return false;
        out_gslot = cr.binding.column_index;
        return true;
    };

    // Candidate info for each promotable aggregate `ai` in `agg.expressions`.
    struct AggPromoteCand {
        idx_t gslot;
        // For projs.size() >= 1: slot in projs[p] traversed by this aggregate (-1 if unused).
        std::vector<int64_t> proj_slots;
    };
    std::map<idx_t, AggPromoteCand> agg_cands;

    // Track projection slots referenced by non-promotable expressions (groups, other aggs, etc.).
    std::vector<std::unordered_set<idx_t>> blocked_proj_slots(projs.size());

    auto mark_blocked_refs = [&](unique_ptr<Expression> &expr, size_t proj_idx) {
        if (!expr || proj_idx >= projs.size()) return;
        const idx_t ptidx = projs[proj_idx]->table_index;
        ExpressionIterator::EnumerateExpression(expr, [&](Expression &child) {
            if (child.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = child.Cast<BoundColumnRefExpression>();
                if (cr.binding.table_index == ptidx) {
                    blocked_proj_slots[proj_idx].insert(cr.binding.column_index);
                }
            }
        });
    };

    if (!projs.empty()) {
        for (size_t g = 0; g < agg.groups.size(); ++g) {
            if (agg.groups[g]) {
                mark_blocked_refs(agg.groups[g], 0u);
            }
        }
    }

    for (size_t ai = 0; ai < agg.expressions.size(); ++ai) {
        const auto &ae = agg.expressions[ai];
        bool matched = false;
        if (ae && ae->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const auto &ba = ae->Cast<BoundAggregateExpression>();
            const std::string fname = ToLowerStr(ba.function.name);
            if ((fname == "min" || fname == "max") && !ba.IsDistinct() && !ba.filter &&
                !ba.order_bys && ba.children.size() == 1u && ba.children[0]) {
                idx_t gslot = 0u;
                if (projs.empty()) {
                    // Direct `agg -> get`: child is `CAST(BoundColumnRef(get, gslot) AS VARCHAR)`.
                    if (match_cast_int64_to_varchar(*ba.children[0], gslot)) {
                        AggPromoteCand cand;
                        cand.gslot = gslot;
                        agg_cands[ai] = std::move(cand);
                        matched = true;
                    }
                } else {
                    // Trace `BoundColumnRef` through `projs[0] -> ... -> projs.back()` down to CAST.
                    const Expression *cur_e = ba.children[0].get();
                    std::vector<int64_t> pslots(projs.size(), -1);
                    bool trace_ok = true;
                    for (size_t p = 0; p < projs.size(); ++p) {
                        if (!cur_e ||
                            cur_e->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                            trace_ok = false;
                            break;
                        }
                        const auto &cr = cur_e->Cast<BoundColumnRefExpression>();
                        if (cr.binding.table_index != projs[p]->table_index ||
                            cr.binding.column_index >= projs[p]->expressions.size()) {
                            trace_ok = false;
                            break;
                        }
                        pslots[p] = static_cast<int64_t>(cr.binding.column_index);
                        cur_e = projs[p]->expressions[cr.binding.column_index].get();
                    }
                    if (trace_ok && cur_e && match_cast_int64_to_varchar(*cur_e, gslot)) {
                        AggPromoteCand cand;
                        cand.gslot = gslot;
                        cand.proj_slots = std::move(pslots);
                        agg_cands[ai] = std::move(cand);
                        matched = true;
                    }
                }
            }
        }
        if (!matched && ae && !projs.empty()) {
            mark_blocked_refs(agg.expressions[ai], 0u);
        }
    }

    if (agg_cands.empty()) {
        return;
    }

    // If projs.size() == 2, any expression in projs[0] that is NOT exclusively a promoted slot
    // (or is blocked) blocks every slot of projs[1] it references!
    if (projs.size() == 2u) {
        std::unordered_set<idx_t> cand_p0_slots;
        for (auto it = agg_cands.begin(); it != agg_cands.end(); ++it) {
            if (!blocked_proj_slots[0].count(static_cast<idx_t>(it->second.proj_slots[0]))) {
                cand_p0_slots.insert(static_cast<idx_t>(it->second.proj_slots[0]));
            }
        }
        for (size_t s0 = 0; s0 < projs[0]->expressions.size(); ++s0) {
            if (cand_p0_slots.count(s0) && !blocked_proj_slots[0].count(s0)) {
                continue;
            }
            if (projs[0]->expressions[s0]) {
                mark_blocked_refs(projs[0]->expressions[s0], 1u);
            }
        }
    }

    // Verify every reference to (agg.aggregate_index, ai) in upper_proj is wrapped in
    // `CAST(... AS BIGINT)`.
    std::unordered_set<idx_t> blocked_agg_slots;
    std::function<void(const Expression &)> check_upper = [&](const Expression &e) {
        if (e.GetExpressionClass() == ExpressionClass::BOUND_CAST &&
            e.return_type.id() == LogicalTypeId::BIGINT) {
            const auto &ce = e.Cast<BoundCastExpression>();
            if (ce.child && ce.child->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = ce.child->Cast<BoundColumnRefExpression>();
                if (cr.binding.table_index == agg.aggregate_index &&
                    agg_cands.count(cr.binding.column_index)) {
                    return; // Safe CAST(min/max AS BIGINT)!
                }
            }
        }
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.binding.table_index == agg.aggregate_index &&
                agg_cands.count(cr.binding.column_index)) {
                blocked_agg_slots.insert(cr.binding.column_index);
                return;
            }
        }
        ExpressionIterator::EnumerateChildren(e, check_upper);
    };
    for (size_t ui = 0; ui < upper_proj.expressions.size(); ++ui) {
        if (upper_proj.expressions[ui]) {
            check_upper(*upper_proj.expressions[ui]);
        }
    }

    // Propagate any blocked aggregate back to every projection slot it shares!
    for (auto it = agg_cands.begin(); it != agg_cands.end(); ++it) {
        if (blocked_agg_slots.count(it->first)) {
            for (size_t p = 0; p < projs.size(); ++p) {
                if (it->second.proj_slots[p] >= 0) {
                    blocked_proj_slots[p].insert(static_cast<idx_t>(it->second.proj_slots[p]));
                }
            }
        }
    }
    // Fixpoint: if a shared projs[1] slot is blocked, block all aggregates using it.
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = agg_cands.begin(); it != agg_cands.end(); ++it) {
            if (blocked_agg_slots.count(it->first)) continue;
            bool is_blk = false;
            for (size_t p = 0; p < projs.size(); ++p) {
                if (it->second.proj_slots[p] >= 0 &&
                    blocked_proj_slots[p].count(static_cast<idx_t>(it->second.proj_slots[p]))) {
                    is_blk = true;
                    break;
                }
            }
            if (is_blk) {
                blocked_agg_slots.insert(it->first);
                for (size_t p = 0; p < projs.size(); ++p) {
                    if (it->second.proj_slots[p] >= 0) {
                        blocked_proj_slots[p].insert(static_cast<idx_t>(it->second.proj_slots[p]));
                    }
                }
                changed = true;
            }
        }
    }

    std::unordered_set<idx_t> promoted_agg_slots;
    std::vector<std::map<idx_t, idx_t>> promoted_proj_slot_to_child_slot(projs.size());
    FunctionBinder fb(ctx);

    for (auto it = agg_cands.begin(); it != agg_cands.end(); ++it) {
        if (blocked_agg_slots.count(it->first)) {
            continue;
        }
        auto &ba = agg.expressions[it->first]->Cast<BoundAggregateExpression>();
        const std::string fname = ToLowerStr(ba.function.name);
        auto &agg_entry = Catalog::GetSystemCatalog(ctx).GetEntry<AggregateFunctionCatalogEntry>(
            ctx, DEFAULT_SCHEMA, fname);
        vector<unique_ptr<Expression>> new_children;
        if (projs.empty()) {
            new_children.push_back(make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT, ColumnBinding(get_table_idx, it->second.gslot)));
        } else {
            new_children.push_back(make_uniq<BoundColumnRefExpression>(
                LogicalType::BIGINT,
                ColumnBinding(projs[0]->table_index,
                              static_cast<idx_t>(it->second.proj_slots[0]))));
        }
        ErrorData bind_err;
        auto best_idx = fb.BindFunction(fname, agg_entry.functions, new_children, bind_err);
        if (!best_idx.IsValid()) {
            continue;
        }
        auto bound_fn = agg_entry.functions.GetFunctionByOffset(best_idx.GetIndex());
        auto rebound = fb.BindAggregateFunction(bound_fn, std::move(new_children), nullptr,
                                                AggregateType::NON_DISTINCT);
        if (!rebound || rebound->return_type.id() != LogicalTypeId::BIGINT) {
            continue;
        }
        rebound->alias = ba.alias;
        agg.expressions[it->first] = std::move(rebound);
        promoted_agg_slots.insert(it->first);
        for (size_t p = 0; p < projs.size(); ++p) {
            const idx_t ps = static_cast<idx_t>(it->second.proj_slots[p]);
            const idx_t child_slot =
                (p + 1u < projs.size()) ? static_cast<idx_t>(it->second.proj_slots[p + 1u])
                                        : it->second.gslot;
            promoted_proj_slot_to_child_slot[p][ps] = child_slot;
        }
    }

    if (promoted_agg_slots.empty()) {
        return;
    }

    // Update promoted projection slots bottom-up (`projs.back()` -> `projs[0]`).
    for (size_t rp = projs.size(); rp > 0u; --rp) {
        const size_t p = rp - 1u;
        const idx_t child_tidx =
            (p + 1u < projs.size()) ? projs[p + 1u]->table_index : get_table_idx;
        for (auto it = promoted_proj_slot_to_child_slot[p].begin();
             it != promoted_proj_slot_to_child_slot[p].end(); ++it) {
            const idx_t ps = it->first;
            const idx_t cs = it->second;
            const string alias = projs[p]->expressions[ps]->alias;
            projs[p]->expressions[ps] = make_uniq<BoundColumnRefExpression>(
                alias, LogicalType::BIGINT, ColumnBinding(child_tidx, cs));
        }
        projs[p]->ResolveOperatorTypes();
    }

    // Strip redundant outer CAST(agg_col AS BIGINT) in upper_proj.
    std::function<void(unique_ptr<Expression> &)> rewrite_upper = [&](unique_ptr<Expression> &e) {
        if (!e) return;
        if (e->GetExpressionClass() == ExpressionClass::BOUND_CAST &&
            e->return_type.id() == LogicalTypeId::BIGINT) {
            auto &ce = e->Cast<BoundCastExpression>();
            if (ce.child && ce.child->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                auto &cr = ce.child->Cast<BoundColumnRefExpression>();
                if (cr.binding.table_index == agg.aggregate_index &&
                    promoted_agg_slots.count(cr.binding.column_index)) {
                    const string alias = e->alias;
                    e = make_uniq<BoundColumnRefExpression>(alias, LogicalType::BIGINT, cr.binding);
                    return;
                }
            }
        }
        ExpressionIterator::EnumerateChildren(*e, rewrite_upper);
    };
    for (size_t ui = 0; ui < upper_proj.expressions.size(); ++ui) {
        rewrite_upper(upper_proj.expressions[ui]);
    }
    agg.ResolveOperatorTypes();
    upper_proj.ResolveOperatorTypes();
}

void CollectCandidateJsonGets(LogicalOperator &op, std::vector<LogicalGet *> &out) {
    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        auto &get = op.Cast<LogicalGet>();
        if (get.function.name == "seq_scan" && get.bind_data) {
            out.push_back(&get);
        }
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            CollectCandidateJsonGets(*op.children[i], out);
        }
    }
}

} // namespace

bool IsLogicalGetProjectedTzdbJson(const LogicalGet &get) {
    if (get.function.name != "seq_scan" || !get.bind_data) {
        return false;
    }
    auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
    if (!tbl.IsDuckTable()) {
        return false;
    }
    auto tz = FindTzdbForDuckTable(tbl.Cast<DuckTableEntry>());
    if (!tz || !tz->has_json_catalog()) {
        return false;
    }
    // Unrewritten logical JSON scan has returned_types matching DuckDB's logical JSON table;
    // rewritten physical subcolumn scan has returned_types == tz->duckdb_types() (physical cols).
    if (get.returned_types.size() != tz->num_cols()) {
        return false;
    }
    for (size_t i = 0; i < tz->num_cols(); ++i) {
        if (get.returned_types[i] != tz->duckdb_types()[i]) {
            return false;
        }
    }
    return true;
}

uint32_t RewriteTzdbJsonPathScans(ClientContext &ctx, unique_ptr<LogicalOperator> &plan) {
    if (!plan) {
        return 0u;
    }
    if (plan->type == LogicalOperatorType::LOGICAL_DELETE ||
        plan->type == LogicalOperatorType::LOGICAL_UPDATE ||
        plan->type == LogicalOperatorType::LOGICAL_INSERT) {
        return 0u;
    }

    std::vector<LogicalGet *> gets;
    CollectCandidateJsonGets(*plan, gets);
    uint32_t rewritten_count = 0u;

    for (size_t gi = 0; gi < gets.size(); ++gi) {
        LogicalGet &get = *gets[gi];
        if (!get.bind_data) continue;
        auto &tbl = get.bind_data->Cast<TableScanBindData>().table;
        if (!tbl.IsDuckTable()) continue;
        auto &dt = tbl.Cast<DuckTableEntry>();
        auto tz = FindTzdbForDuckTable(ctx, dt);
        if (!tz || !tz->has_json_catalog() || IsLogicalGetProjectedTzdbJson(get)) {
            continue;
        }

        const auto &lcols = tz->json_logical_cols();
        const auto &col_ids = get.GetColumnIds();
        const bool has_proj = !get.projection_ids.empty();
        const size_t num_out_slots = has_proj ? get.projection_ids.size() : col_ids.size();

        std::unordered_map<idx_t, uint32_t> json_slot_to_lcol;
        std::unordered_map<idx_t, ColumnIndex> non_json_slot_to_cid;
        for (size_t slot = 0; slot < num_out_slots; ++slot) {
            const idx_t cid_pos = has_proj ? get.projection_ids[slot] : slot;
            if (cid_pos >= col_ids.size()) continue;
            const ColumnIndex &ci = col_ids[cid_pos];
            if (ci.IsVirtualColumn()) {
                non_json_slot_to_cid[cid_pos] = ci;
                continue;
            }
            const uint32_t lc = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (lc >= lcols.size()) continue;
            if (lcols[lc].is_json) {
                json_slot_to_lcol[cid_pos] = lc;
            } else {
                non_json_slot_to_cid[cid_pos] = ColumnIndex(lcols[lc].direct_phys_col_idx);
            }
        }

        // LogicalGet::table_filters is keyed by absolute logical column index (col_idx),
        // NOT by position in `col_ids`.
        std::map<uint32_t, unique_ptr<TableFilter>> rewritten_filters;
        bool filters_ok = true;
        for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end();
             ++it) {
            const uint32_t lc = static_cast<uint32_t>(it->first);
            if (lc >= lcols.size()) {
                filters_ok = false;
                break;
            }
            if (lcols[lc].is_json) {
                if (!it->second ||
                    !RewriteJsonTableFilter(*it->second, *tz, lc, rewritten_filters)) {
                    filters_ok = false;
                    break;
                }
            } else {
                if (it->second) {
                    AddTableFilterToMap(rewritten_filters, lcols[lc].direct_phys_col_idx,
                                        it->second->Copy());
                }
            }
        }
        auto fallback_to_logical_json_scan = [&]() {
            get.function = MakeTzdbScanTableFunction(!get.projection_ids.empty());
            get.bind_data = MakeTzdbScanBindData(tz, /*logical_json_mode=*/true);
            get.estimated_cardinality = static_cast<idx_t>(tz->total_rows());
            get.has_estimated_cardinality = true;
        };

        if (!filters_ok) {
            fallback_to_logical_json_scan();
            continue;
        }

        // Seed JSON bindings from LogicalGet, then follow passthrough aliases through
        // intermediate LogicalProjection nodes (e.g., DuckDB CSE projections).
        std::unordered_map<uint64_t, uint32_t> json_bindings;
        for (auto it = json_slot_to_lcol.begin(); it != json_slot_to_lcol.end(); ++it) {
            json_bindings[MakeBindingKey(get.table_index, it->first)] = it->second;
        }
        std::vector<PassthroughProjInfo> passthrough_projs;
        std::unordered_map<const LogicalOperator *, std::unordered_set<idx_t>> skip_slots;
        CollectPassthroughJsonAliases(*plan, nullptr, json_bindings, passthrough_projs, skip_slots);

        JsonScanAnalysis analysis;
        for (auto it = rewritten_filters.begin(); it != rewritten_filters.end(); ++it) {
            analysis.needed_phys_cols.insert(it->first);
        }
        InspectPlanForJsonScan(*plan, &get, json_bindings, skip_slots, *tz, analysis);
        if (!analysis.safe) {
            fallback_to_logical_json_scan();
            continue;
        }
        if (analysis.needed_phys_cols.empty() && non_json_slot_to_cid.empty()) {
            // Pure COUNT(*) or zero-column scan with no JSON expression references.
            // Keep physical schema with an empty/virtual column if present so fast count works.
            if (col_ids.size() == 1u && col_ids[0].IsVirtualColumn()) {
                get.returned_types.assign(tz->duckdb_types().begin(), tz->duckdb_types().end());
                get.names.assign(tz->col_names().begin(), tz->col_names().end());
                get.ResolveOperatorTypes();
                ++rewritten_count;
            } else {
                fallback_to_logical_json_scan();
            }
            continue;
        }

        // Propagate needed physical subcolumns top-down through passthrough projections.
        for (size_t rp = passthrough_projs.size(); rp > 0u; --rp) {
            const PassthroughProjInfo &pinfo = passthrough_projs[rp - 1u];
            auto nit = analysis.needed_phys_by_table.find(pinfo.proj->table_index);
            if (nit == analysis.needed_phys_by_table.end() || nit->second.empty()) {
                continue;
            }
            // All passthrough slots in this projection come from a child table_index.
            const idx_t src_tidx = pinfo.dead_slot_to_src_table.begin()->second;
            for (auto pit = nit->second.begin(); pit != nit->second.end(); ++pit) {
                analysis.needed_phys_by_table[src_tidx].insert(*pit);
            }
        }

        // Build new physical column_ids list on `get`:
        // 1) Passthrough non-JSON slots (preserving their physical indices)
        // 2) Needed promoted JSON subcolumns (in deterministic ascending physical index order)
        vector<ColumnIndex> new_col_ids;
        std::unordered_map<idx_t, idx_t> old_slot_to_new_slot;
        std::unordered_map<idx_t, std::unordered_map<uint32_t, idx_t>> table_phys_to_slot;
        std::unordered_map<idx_t, uint32_t> new_slot_to_phys;

        auto &get_phys_map = table_phys_to_slot[get.table_index];
        for (auto it = non_json_slot_to_cid.begin(); it != non_json_slot_to_cid.end(); ++it) {
            const idx_t new_slot = new_col_ids.size();
            new_col_ids.push_back(it->second);
            old_slot_to_new_slot[it->first] = new_slot;
            if (!it->second.IsVirtualColumn()) {
                const uint32_t pcol = static_cast<uint32_t>(it->second.GetPrimaryIndex());
                get_phys_map[pcol] = new_slot;
                new_slot_to_phys[new_slot] = pcol;
            }
        }
        for (auto it = analysis.needed_phys_cols.begin(); it != analysis.needed_phys_cols.end();
             ++it) {
            const uint32_t pcol = *it;
            if (get_phys_map.count(pcol)) continue;
            const idx_t new_slot = new_col_ids.size();
            new_col_ids.push_back(ColumnIndex(pcol));
            get_phys_map[pcol] = new_slot;
            new_slot_to_phys[new_slot] = pcol;
        }

        // Apply rewrite to `get` first.
        get.returned_types.assign(tz->duckdb_types().begin(), tz->duckdb_types().end());
        get.names.assign(tz->col_names().begin(), tz->col_names().end());
        get.SetColumnIds(std::move(new_col_ids));
        get.projection_ids.clear();
        get.ResolveOperatorTypes();

        get.table_filters.filters.clear();
        for (auto it = rewritten_filters.begin(); it != rewritten_filters.end(); ++it) {
            // LogicalGet::table_filters is keyed by absolute physical column primary index;
            // PhysicalPlanGenerator / CopyNativeScanFilters translate to column_ids slot indices.
            get.table_filters.filters.emplace(it->first, std::move(it->second));
        }

        // Rewrite passthrough projections bottom-up: first rewrite their non-passthrough
        // expressions, then replace dead JSON passthrough slots with needed physical subcolumns.
        std::unordered_set<const LogicalOperator *> rewritten_ops;
        for (size_t pi = 0; pi < passthrough_projs.size(); ++pi) {
            const PassthroughProjInfo &pinfo = passthrough_projs[pi];
            LogicalProjection &proj = *pinfo.proj;
            const auto &dead_map = pinfo.dead_slot_to_src_table;
            for (size_t s = 0; s < proj.expressions.size(); ++s) {
                if (dead_map.count(s)) continue;
                RewriteExpressionForJsonScan(ctx, proj.expressions[s], get.table_index,
                                             json_bindings, old_slot_to_new_slot,
                                             table_phys_to_slot, *tz);
            }

            std::vector<idx_t> free_dead_slots;
            free_dead_slots.reserve(dead_map.size());
            for (auto dit = dead_map.begin(); dit != dead_map.end(); ++dit) {
                free_dead_slots.push_back(dit->first);
            }
            const idx_t src_tidx = dead_map.begin()->second;
            size_t dead_cursor = 0u;
            auto &proj_phys_map = table_phys_to_slot[proj.table_index];
            auto nit = analysis.needed_phys_by_table.find(proj.table_index);
            if (nit != analysis.needed_phys_by_table.end()) {
                for (auto pit = nit->second.begin(); pit != nit->second.end(); ++pit) {
                    const uint32_t pcol = *pit;
                    const idx_t src_slot = table_phys_to_slot.at(src_tidx).at(pcol);
                    auto ref = make_uniq<BoundColumnRefExpression>(
                        tz->duckdb_types()[pcol], ColumnBinding(src_tidx, src_slot));
                    if (dead_cursor < free_dead_slots.size()) {
                        const idx_t slot = free_dead_slots[dead_cursor++];
                        proj.expressions[slot] = std::move(ref);
                        proj_phys_map[pcol] = slot;
                    } else {
                        const idx_t slot = proj.expressions.size();
                        proj.expressions.push_back(std::move(ref));
                        proj_phys_map[pcol] = slot;
                    }
                }
            }
            while (dead_cursor < free_dead_slots.size()) {
                const idx_t slot = free_dead_slots[dead_cursor++];
                proj.expressions[slot] = make_uniq<BoundConstantExpression>(Value::BOOLEAN(false));
            }
            proj.ResolveOperatorTypes();
            rewritten_ops.insert(&proj);
        }

        RewritePlanForJsonScan(ctx, *plan, &get, rewritten_ops, get.table_index, json_bindings,
                               old_slot_to_new_slot, table_phys_to_slot, *tz);

        // Optional exact ZoneMap-proven optimization: CAST(MIN/MAX(j->>'$.int') AS BIGINT) -> MIN/MAX(BIGINT)
        TryPromoteSameDigitIntMinMax(ctx, *plan, get.table_index, new_slot_to_phys, *tz);
        ++rewritten_count;
    }

    return rewritten_count;
}

} // namespace tqex
} // namespace duckdb
