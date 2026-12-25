// SPDX-License-Identifier: Apache-2.0
// Rollup Aggregate Subsumption Pass (Pass 2.5).
// Matches coarser GROUP BY / global ungrouped aggregate consumers against finer cached producers
// in the same row domain with strict decomposability and bind-info equivalence guards.
// Strict -std=c++11.

#include "planner/dag_cse_rollup.hpp"

#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/string_type.hpp"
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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint64_t kRollupFnvOffsetBasis = 14695981039346656037ULL;
static const uint64_t kRollupFnvPrime = 1099511628211ULL;
static const uint64_t kRollupSubsumedTagBit = (1ULL << 63);

uint64_t RollupHashStr64(const std::string &s) {
    uint64_t h = kRollupFnvOffsetBasis;
    const uint64_t len = static_cast<uint64_t>(s.size());
    for (int shift = 0; shift < 64; shift += 8) {
        h ^= static_cast<uint64_t>((len >> shift) & 0xFFULL);
        h *= kRollupFnvPrime;
    }
    for (size_t i = 0u; i < s.size(); ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(s[i]));
        h *= kRollupFnvPrime;
    }
    h &= (~kRollupSubsumedTagBit);
    return (h == 0ULL) ? 1ULL : h;
}

uint64_t PackRollupBinding(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

void MarkRollupSubtreeDead(const ExecNode &node, std::unordered_set<const ExecNode *> &dead) {
    dead.insert(&node);
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            MarkRollupSubtreeDead(*node.children[c], dead);
        }
    }
}

void MarkRollupDescendantsDead(const ExecNode &node, std::unordered_set<const ExecNode *> &dead) {
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            MarkRollupSubtreeDead(*node.children[c], dead);
        }
    }
}

bool IsNodeDescendantOf(const ExecNode *candidate, const ExecNode *ancestor, int depth) {
    if (candidate == nullptr || ancestor == nullptr || depth > 128) {
        return false;
    }
    for (size_t c = 0u; c < ancestor->children.size(); ++c) {
        if (!ancestor->children[c]) {
            continue;
        }
        if (ancestor->children[c].get() == candidate ||
            IsNodeDescendantOf(candidate, ancestor->children[c].get(), depth + 1)) {
            return true;
        }
    }
    return false;
}

bool ExprHasOpaqueBindInfo(const Expression &expr, int depth) {
    if (depth > 96) {
        return true;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        if (expr.Cast<BoundFunctionExpression>().bind_info) {
            return true;
        }
    } else if (cls == ExpressionClass::BOUND_AGGREGATE) {
        if (expr.Cast<BoundAggregateExpression>().bind_info) {
            return true;
        }
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprHasOpaqueBindInfo(child, depth + 1)) {
            found = true;
        }
    });
    return found;
}

const ExecNode *FindBaseScanLeaf(const ExecNode &agg_node, bool &has_opaque_filter_bind_out) {
    has_opaque_filter_bind_out = false;
    if (agg_node.children.size() != 1u || !agg_node.children[0]) {
        return nullptr;
    }
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 8 && cur != nullptr &&
                      (cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION);
         ++hop) {
        if (cur->kind == ExecNodeKind::FILTER) {
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (cur->expressions[i] && ExprHasOpaqueBindInfo(*cur->expressions[i], 0)) {
                    has_opaque_filter_bind_out = true;
                }
            }
        }
        if (cur->children.size() != 1u || !cur->children[0]) {
            return nullptr;
        }
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::SEQ_SCAN) {
        return nullptr;
    }
    for (size_t i = 0u; i < cur->expressions.size(); ++i) {
        if (cur->expressions[i] && ExprHasOpaqueBindInfo(*cur->expressions[i], 0)) {
            has_opaque_filter_bind_out = true;
        }
    }
    return cur;
}

bool VerifyDomainBindInfoEquivalent(const AggSubsumptionProfile &c_prof,
                                    const AggSubsumptionProfile &p_prof) {
    if (c_prof.is_base_scan_mode != p_prof.is_base_scan_mode) {
        return false;
    }
    if (!c_prof.is_base_scan_mode) {
        if (c_prof.agg_node->children.size() != 1u || p_prof.agg_node->children.size() != 1u ||
            !c_prof.agg_node->children[0] || !p_prof.agg_node->children[0]) {
            return false;
        }
        return DagCseVerifyNodeSubtreeExactBindInfo(*c_prof.agg_node->children[0],
                                                   *p_prof.agg_node->children[0], 0);
    }
    bool c_opaque = false;
    bool p_opaque = false;
    const ExecNode *c_scan = FindBaseScanLeaf(*c_prof.agg_node, c_opaque);
    const ExecNode *p_scan = FindBaseScanLeaf(*p_prof.agg_node, p_opaque);
    if (c_scan == nullptr || p_scan == nullptr ||
        c_scan->table_function.name != p_scan->table_function.name ||
        !FunctionData::Equals(c_scan->bind_data.get(), p_scan->bind_data.get())) {
        return false;
    }
    if (c_opaque || p_opaque) {
        return DagCseVerifyNodeSubtreeExactBindInfo(*c_prof.agg_node->children[0],
                                                   *p_prof.agg_node->children[0], 0);
    }
    return true;
}

// Canonicalizes an expression to a slot-normalized string (for Mode-1 BoundReferenceExpression
// or Mode-2 BoundColumnRefExpression mapped via child_bind_to_slot).
bool CanonicalizeArgExpr(const Expression &expr,
                         const std::unordered_map<uint64_t, uint32_t> *bind_to_slot,
                         std::ostringstream &oss,
                         int depth) {
    if (depth > 96 || expr.IsVolatile() || expr.HasSubquery()) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    oss << "(" << static_cast<int>(cls) << ":" << static_cast<int>(expr.GetExpressionType()) << ":"
        << expr.return_type.ToString() << "|";
    switch (cls) {
    case ExpressionClass::BOUND_COLUMN_REF: {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || bind_to_slot == nullptr) {
            return false;
        }
        std::unordered_map<uint64_t, uint32_t>::const_iterator it =
            bind_to_slot->find(PackRollupBinding(cr.binding));
        if (it == bind_to_slot->end()) {
            return false;
        }
        oss << "S" << it->second << ")";
        return true;
    }
    case ExpressionClass::BOUND_REF: {
        oss << "S" << expr.Cast<BoundReferenceExpression>().index << ")";
        return true;
    }
    case ExpressionClass::BOUND_CONSTANT: {
        const BoundConstantExpression &ce = expr.Cast<BoundConstantExpression>();
        if (ce.value.IsNull()) {
            oss << "NULL:" << ce.value.type().ToString() << ")";
        } else {
            oss << "C:" << ce.value.type().ToString() << ":" << ce.value.ToString() << ")";
        }
        return true;
    }
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        oss << "CAST:" << (ce.try_cast ? 1 : 0) << ":";
        if (!ce.child || !CanonicalizeArgExpr(*ce.child, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        oss << "FN:" << fn.function.catalog_name << "." << fn.function.schema_name << "."
            << fn.function.name << ":" << fn.function.extra_info << ":"
            << (fn.is_operator ? 1 : 0) << ":" << (fn.bind_info ? 1 : 0) << "[";
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!fn.children[i] ||
                !CanonicalizeArgExpr(*fn.children[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "])";
        return true;
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right ||
            !CanonicalizeArgExpr(*cmp.left, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ",";
        if (!CanonicalizeArgExpr(*cmp.right, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
        const BoundConjunctionExpression &conj = expr.Cast<BoundConjunctionExpression>();
        std::vector<std::string> parts;
        parts.reserve(conj.children.size());
        for (size_t i = 0u; i < conj.children.size(); ++i) {
            if (!conj.children[i]) {
                return false;
            }
            std::ostringstream sub;
            if (!CanonicalizeArgExpr(*conj.children[i], bind_to_slot, sub, depth + 1)) {
                return false;
            }
            parts.push_back(sub.str());
        }
        std::sort(parts.begin(), parts.end());
        for (size_t i = 0u; i < parts.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            oss << parts[i];
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        oss << "OP[";
        for (size_t i = 0u; i < op.children.size(); ++i) {
            if (i > 0u) {
                oss << ",";
            }
            if (!op.children[i] ||
                !CanonicalizeArgExpr(*op.children[i], bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << "])";
        return true;
    }
    case ExpressionClass::BOUND_BETWEEN: {
        const BoundBetweenExpression &bt = expr.Cast<BoundBetweenExpression>();
        oss << "BTW:" << (bt.lower_inclusive ? 1 : 0) << ":" << (bt.upper_inclusive ? 1 : 0) << ":";
        if (!bt.input || !bt.lower || !bt.upper ||
            !CanonicalizeArgExpr(*bt.input, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ",";
        if (!CanonicalizeArgExpr(*bt.lower, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ",";
        if (!CanonicalizeArgExpr(*bt.upper, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << ")";
        return true;
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &cs = expr.Cast<BoundCaseExpression>();
        oss << "CASE[";
        for (size_t i = 0u; i < cs.case_checks.size(); ++i) {
            if (!cs.case_checks[i].when_expr || !cs.case_checks[i].then_expr) {
                return false;
            }
            if (i > 0u) {
                oss << ";";
            }
            if (!CanonicalizeArgExpr(*cs.case_checks[i].when_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
            oss << "->";
            if (!CanonicalizeArgExpr(*cs.case_checks[i].then_expr, bind_to_slot, oss, depth + 1)) {
                return false;
            }
        }
        oss << ";ELSE=";
        if (!cs.else_expr || !CanonicalizeArgExpr(*cs.else_expr, bind_to_slot, oss, depth + 1)) {
            return false;
        }
        oss << "])";
        return true;
    }
    default:
        return false;
    }
}

void BuildChildBindMap(const AggSubsumptionProfile &prof,
                       std::unordered_map<uint64_t, uint32_t> &bmap_out) {
    bmap_out.clear();
    if (prof.is_base_scan_mode || prof.agg_node == nullptr || prof.agg_node->children.size() != 1u ||
        !prof.agg_node->children[0]) {
        return;
    }
    const vector<ColumnBinding> &cb = prof.agg_node->children[0]->output_bindings;
    for (size_t i = 0u; i < cb.size(); ++i) {
        bmap_out[PackRollupBinding(cb[i])] = static_cast<uint32_t>(i);
    }
}

bool CanonicalArgMatches(const Expression &a,
                         const std::unordered_map<uint64_t, uint32_t> *a_bmap,
                         const Expression &b,
                         const std::unordered_map<uint64_t, uint32_t> *b_bmap) {
    std::ostringstream sa;
    std::ostringstream sb;
    if (!CanonicalizeArgExpr(a, a_bmap, sa, 0) || !CanonicalizeArgExpr(b, b_bmap, sb, 0)) {
        return false;
    }
    return sa.str() == sb.str() && DagCseVerifyExprBindInfoEquivalent(a, b, 0);
}

// Returns unwrapped inner expression if `expr` is a null-preserving numeric widening CAST to DOUBLE.
const Expression *UnwrapNullPreservingDoubleCast(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CAST) {
        return nullptr;
    }
    const BoundCastExpression &bc = expr.Cast<BoundCastExpression>();
    if (bc.try_cast || !bc.child || bc.return_type.id() != LogicalTypeId::DOUBLE) {
        return nullptr;
    }
    switch (bc.child->return_type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DECIMAL:
        return bc.child.get();
    default:
        return nullptr;
    }
}

bool IsRollupSumTypeSupported(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        return true;
    case LogicalTypeId::DECIMAL:
        return DecimalType::GetWidth(lt) <= 38u;
    default:
        return false;
    }
}

bool IsRollupMinMaxTypeSupported(const LogicalType &lt) {
    if (lt.id() == LogicalTypeId::VARCHAR && !StringType::GetCollation(lt).empty()) {
        return false;
    }
    const ColumnTypeInfo info = ResolveColumnType(lt);
    return info.Supported() && !info.UsesKeyEncoding() && !info.IsNativeNested() &&
           info.encoding != ColumnValueEncoding::NULL_VALUE;
}

bool IsCleanSimpleAggEntry(const ExecNode &node, size_t agg_idx, const Expression &canon_agg) {
    if (agg_idx >= node.extended_agg_specs.size() ||
        canon_agg.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const ExecExtendedAggSpec &sp = node.extended_agg_specs[agg_idx];
    const BoundAggregateExpression &ba = canon_agg.Cast<BoundAggregateExpression>();
    if (sp.is_distinct || ba.IsDistinct() || sp.has_filter || ba.filter != nullptr ||
        sp.has_order_arg || (ba.order_bys && !ba.order_bys->orders.empty()) ||
        sp.is_extended_op || sp.is_m4_general_agg || sp.is_quantile || sp.is_first_any_value) {
        return false;
    }
    return true;
}

enum NormalizedAggFn {
    NORM_AGG_UNSUPPORTED = 0,
    NORM_AGG_COUNT_STAR = 1,
    NORM_AGG_COUNT = 2,
    NORM_AGG_SUM = 3,
    NORM_AGG_MIN = 4,
    NORM_AGG_MAX = 5,
    NORM_AGG_AVG = 6
};

NormalizedAggFn ClassifyAggFunction(const BoundAggregateExpression &ba) {
    const std::string lname = CanonicalFuncName(ba);
    if (lname == "count_star" || (lname == "count" && ba.children.empty())) {
        return NORM_AGG_COUNT_STAR;
    }
    if (lname == "count" && ba.children.size() == 1u && ba.children[0]) {
        return NORM_AGG_COUNT;
    }
    if ((lname == "sum" || lname == "sum_no_overflow") && ba.children.size() == 1u &&
        ba.children[0]) {
        return NORM_AGG_SUM;
    }
    if (lname == "min" && ba.children.size() == 1u && ba.children[0]) {
        return NORM_AGG_MIN;
    }
    if (lname == "max" && ba.children.size() == 1u && ba.children[0]) {
        return NORM_AGG_MAX;
    }
    if (lname == "avg" && ba.children.size() == 1u && ba.children[0]) {
        return NORM_AGG_AVG;
    }
    return NORM_AGG_UNSUPPORTED;
}

bool IsAggNodeRollupEligible(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || node.children.size() != 1u || !node.children[0]) {
        return false;
    }
    if (node.has_agg_filters || node.has_grouping_sets || !node.grouping_functions.empty() ||
        node.grouping_sets.size() > 1u || node.groups.size() > TENZZA_AGG_MAX_KEYS) {
        return false;
    }
    if (node.output_bindings.size() != node.groups.size() + node.expressions.size() ||
        node.output_types.size() != node.output_bindings.size() ||
        node.extended_agg_specs.size() != node.expressions.size()) {
        return false;
    }
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        const LogicalType &gt = node.output_types[g];
        if (gt.id() == LogicalTypeId::VARCHAR && !StringType::GetCollation(gt).empty()) {
            return false;
        }
    }
    return true;
}

bool TryBuildRollupMapping(const AggSubsumptionProfile &c_prof,
                           const AggSubsumptionProfile &p_prof,
                           std::vector<size_t> &group_cols_out,
                           std::vector<RollupAggSpec> &agg_ops_out) {
    group_cols_out.clear();
    agg_ops_out.clear();
    const ExecNode &c_node = *c_prof.agg_node;
    const ExecNode &p_node = *p_prof.agg_node;

    if (!IsAggNodeRollupEligible(c_node) || !IsAggNodeRollupEligible(p_node)) {
        return false;
    }
    if (c_prof.canon_groups.size() >= p_prof.canon_groups.size()) {
        return false;
    }
    if (!VerifyDomainBindInfoEquivalent(c_prof, p_prof)) {
        return false;
    }

    // 1. Verify strict group subset: every group key in C matches a distinct group key in P.
    const size_t num_c_groups = c_prof.canon_groups.size();
    const size_t num_p_groups = p_prof.canon_groups.size();
    std::vector<uint8_t> used_p_group(num_p_groups, 0u);
    group_cols_out.reserve(num_c_groups);
    for (size_t g = 0u; g < num_c_groups; ++g) {
        size_t matched_pg = num_p_groups;
        for (size_t pg = 0u; pg < num_p_groups; ++pg) {
            if (used_p_group[pg] != 0u) {
                continue;
            }
            if (c_prof.group_sigs[g] == p_prof.group_sigs[pg] &&
                c_node.output_types[g] == p_node.output_types[pg] &&
                DagCseVerifyExprBindInfoEquivalent(*c_prof.canon_groups[g],
                                                   *p_prof.canon_groups[pg], 0)) {
                matched_pg = pg;
                break;
            }
        }
        if (matched_pg == num_p_groups) {
            return false;
        }
        used_p_group[matched_pg] = 1u;
        group_cols_out.push_back(matched_pg);
    }

    // 2. Prepare slot maps for Mode-2 child-expression comparison.
    std::unordered_map<uint64_t, uint32_t> c_bmap;
    std::unordered_map<uint64_t, uint32_t> p_bmap;
    BuildChildBindMap(c_prof, c_bmap);
    BuildChildBindMap(p_prof, p_bmap);
    const std::unordered_map<uint64_t, uint32_t> *c_bmap_ptr =
        c_prof.is_base_scan_mode ? nullptr : &c_bmap;
    const std::unordered_map<uint64_t, uint32_t> *p_bmap_ptr =
        p_prof.is_base_scan_mode ? nullptr : &p_bmap;

    // 3. Verify every aggregate in C is strictly decomposable from clean aggregates in P.
    const size_t num_c_aggs = c_prof.canon_aggs.size();
    const size_t num_p_aggs = p_prof.canon_aggs.size();
    agg_ops_out.reserve(num_c_aggs);

    for (size_t a = 0u; a < num_c_aggs; ++a) {
        if (!c_prof.canon_aggs[a] || !IsCleanSimpleAggEntry(c_node, a, *c_prof.canon_aggs[a])) {
            return false;
        }
        const BoundAggregateExpression &ba_c =
            c_prof.canon_aggs[a]->Cast<BoundAggregateExpression>();
        const NormalizedAggFn c_fn = ClassifyAggFunction(ba_c);
        const LogicalType &c_out_type = c_node.output_types[num_c_groups + a];
        if (c_fn == NORM_AGG_UNSUPPORTED) {
            return false;
        }

        if (c_fn == NORM_AGG_COUNT_STAR) {
            if (c_out_type.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            size_t found_p = num_p_aggs;
            for (size_t pa = 0u; pa < num_p_aggs; ++pa) {
                if (!p_prof.canon_aggs[pa] ||
                    !IsCleanSimpleAggEntry(p_node, pa, *p_prof.canon_aggs[pa])) {
                    continue;
                }
                const BoundAggregateExpression &ba_p =
                    p_prof.canon_aggs[pa]->Cast<BoundAggregateExpression>();
                if (ClassifyAggFunction(ba_p) == NORM_AGG_COUNT_STAR &&
                    p_node.output_types[num_p_groups + pa].id() == LogicalTypeId::BIGINT) {
                    found_p = pa;
                    break;
                }
            }
            if (found_p == num_p_aggs) {
                return false;
            }
            RollupAggSpec spec;
            spec.kind = RollupAggKind::SUM_OF_COUNT;
            spec.src_col_idx = num_p_groups + found_p;
            agg_ops_out.push_back(spec);
            continue;
        }

        if (c_fn == NORM_AGG_COUNT) {
            if (c_out_type.id() != LogicalTypeId::BIGINT) {
                return false;
            }
            size_t found_p = num_p_aggs;
            for (size_t pa = 0u; pa < num_p_aggs; ++pa) {
                if (!p_prof.canon_aggs[pa] ||
                    !IsCleanSimpleAggEntry(p_node, pa, *p_prof.canon_aggs[pa])) {
                    continue;
                }
                const BoundAggregateExpression &ba_p =
                    p_prof.canon_aggs[pa]->Cast<BoundAggregateExpression>();
                if (ClassifyAggFunction(ba_p) == NORM_AGG_COUNT &&
                    p_node.output_types[num_p_groups + pa].id() == LogicalTypeId::BIGINT &&
                    CanonicalArgMatches(*ba_c.children[0], c_bmap_ptr, *ba_p.children[0],
                                        p_bmap_ptr)) {
                    found_p = pa;
                    break;
                }
            }
            if (found_p == num_p_aggs) {
                return false;
            }
            RollupAggSpec spec;
            spec.kind = RollupAggKind::SUM_OF_COUNT;
            spec.src_col_idx = num_p_groups + found_p;
            agg_ops_out.push_back(spec);
            continue;
        }

        if (c_fn == NORM_AGG_SUM) {
            if (!IsRollupSumTypeSupported(c_out_type)) {
                return false;
            }
            size_t found_p = num_p_aggs;
            for (size_t pa = 0u; pa < num_p_aggs; ++pa) {
                if (!p_prof.canon_aggs[pa] ||
                    !IsCleanSimpleAggEntry(p_node, pa, *p_prof.canon_aggs[pa])) {
                    continue;
                }
                const BoundAggregateExpression &ba_p =
                    p_prof.canon_aggs[pa]->Cast<BoundAggregateExpression>();
                if (ClassifyAggFunction(ba_p) == NORM_AGG_SUM &&
                    p_node.output_types[num_p_groups + pa] == c_out_type &&
                    CanonicalArgMatches(*ba_c.children[0], c_bmap_ptr, *ba_p.children[0],
                                        p_bmap_ptr)) {
                    found_p = pa;
                    break;
                }
            }
            if (found_p == num_p_aggs) {
                return false;
            }
            RollupAggSpec spec;
            spec.kind = RollupAggKind::SUM;
            spec.src_col_idx = num_p_groups + found_p;
            agg_ops_out.push_back(spec);
            continue;
        }

        if (c_fn == NORM_AGG_MIN || c_fn == NORM_AGG_MAX) {
            if (!IsRollupMinMaxTypeSupported(c_out_type)) {
                return false;
            }
            size_t found_p = num_p_aggs;
            for (size_t pa = 0u; pa < num_p_aggs; ++pa) {
                if (!p_prof.canon_aggs[pa] ||
                    !IsCleanSimpleAggEntry(p_node, pa, *p_prof.canon_aggs[pa])) {
                    continue;
                }
                const BoundAggregateExpression &ba_p =
                    p_prof.canon_aggs[pa]->Cast<BoundAggregateExpression>();
                if (ClassifyAggFunction(ba_p) == c_fn &&
                    p_node.output_types[num_p_groups + pa] == c_out_type &&
                    CanonicalArgMatches(*ba_c.children[0], c_bmap_ptr, *ba_p.children[0],
                                        p_bmap_ptr)) {
                    found_p = pa;
                    break;
                }
            }
            if (found_p == num_p_aggs) {
                return false;
            }
            RollupAggSpec spec;
            spec.kind = (c_fn == NORM_AGG_MIN) ? RollupAggKind::MIN : RollupAggKind::MAX;
            spec.src_col_idx = num_p_groups + found_p;
            agg_ops_out.push_back(spec);
            continue;
        }

        // NORM_AGG_AVG: requires DOUBLE return type and P computing BOTH sum(x) and count(x)
        // (or count_star only when x is a proven non-null constant).
        if (c_out_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        const Expression &avg_arg = *ba_c.children[0];
        const Expression *unwrapped_arg = UnwrapNullPreservingDoubleCast(avg_arg);
        const bool arg_is_non_null_const =
            (avg_arg.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
             !avg_arg.Cast<BoundConstantExpression>().value.IsNull());

        size_t found_sum_p = num_p_aggs;
        size_t found_cnt_p = num_p_aggs;
        for (size_t pa = 0u; pa < num_p_aggs; ++pa) {
            if (!p_prof.canon_aggs[pa] ||
                !IsCleanSimpleAggEntry(p_node, pa, *p_prof.canon_aggs[pa])) {
                continue;
            }
            const BoundAggregateExpression &ba_p =
                p_prof.canon_aggs[pa]->Cast<BoundAggregateExpression>();
            const NormalizedAggFn p_fn = ClassifyAggFunction(ba_p);
            const LogicalType &p_out_type = p_node.output_types[num_p_groups + pa];
            if (found_sum_p == num_p_aggs && p_fn == NORM_AGG_SUM &&
                IsRollupSumTypeSupported(p_out_type)) {
                uint64_t cast_meta = 0ULL;
                if (PlanGpuCast(p_out_type, LogicalType::DOUBLE, cast_meta) &&
                    CanonicalArgMatches(avg_arg, c_bmap_ptr, *ba_p.children[0], p_bmap_ptr)) {
                    found_sum_p = pa;
                }
            }
            if (found_cnt_p == num_p_aggs && p_out_type.id() == LogicalTypeId::BIGINT) {
                if (p_fn == NORM_AGG_COUNT) {
                    if (CanonicalArgMatches(avg_arg, c_bmap_ptr, *ba_p.children[0], p_bmap_ptr) ||
                        (unwrapped_arg != nullptr &&
                         CanonicalArgMatches(*unwrapped_arg, c_bmap_ptr, *ba_p.children[0],
                                             p_bmap_ptr))) {
                        found_cnt_p = pa;
                    }
                } else if (p_fn == NORM_AGG_COUNT_STAR && arg_is_non_null_const) {
                    found_cnt_p = pa;
                }
            }
        }
        if (found_sum_p == num_p_aggs || found_cnt_p == num_p_aggs) {
            return false;
        }
        RollupAggSpec spec;
        spec.kind = RollupAggKind::AVG_FROM_SUM_COUNT;
        spec.src_col_idx = num_p_groups + found_sum_p;
        spec.src_count_col_idx = num_p_groups + found_cnt_p;
        agg_ops_out.push_back(spec);
    }

    return true;
}

uint64_t AllocateUniqueProducerGroupKey(const AggSubsumptionProfile &p_prof,
                                        size_t ordinal,
                                        std::unordered_set<uint64_t> &used_keys) {
    std::ostringstream ks;
    ks << p_prof.domain_and_groups_key << "|ROLLUP_PROD|" << ordinal << "|";
    for (size_t a = 0u; a < p_prof.agg_sigs.size(); ++a) {
        if (a > 0u) {
            ks << ",";
        }
        ks << p_prof.agg_sigs[a];
    }
    uint64_t gkey = RollupHashStr64(ks.str());
    while (gkey == 0ULL || used_keys.count(gkey) != 0u) {
        gkey = (gkey + 1ULL) & (~kRollupSubsumedTagBit);
        if (gkey == 0ULL) {
            gkey = 1ULL;
        }
    }
    used_keys.insert(gkey);
    return gkey;
}

} // namespace

void RunDagCseRollupSubsumptionPass(const std::vector<AggSubsumptionProfile> &agg_profiles,
                                    DagCtePlanSummary &summary,
                                    std::unordered_set<const ExecNode *> &bound_nodes,
                                    std::unordered_set<const ExecNode *> &dead_nodes) {
    if (agg_profiles.size() < 2u) {
        return;
    }

    // Track all existing cache keys so newly bound rollup producers never collide.
    std::unordered_set<uint64_t> used_keys;
    for (std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator it =
             summary.bindings.begin();
         it != summary.bindings.end(); ++it) {
        if (it->second.group_key != 0ULL) {
            used_keys.insert(it->second.group_key);
        }
    }

    // Bucket live aggregate profiles by identical row domain (`domain_key`).
    std::unordered_map<std::string, std::vector<size_t>> domain_buckets;
    std::vector<std::string> domain_order;
    for (size_t i = 0u; i < agg_profiles.size(); ++i) {
        const AggSubsumptionProfile &prof = agg_profiles[i];
        if (!prof.valid || prof.agg_node == nullptr || prof.domain_key.empty() ||
            dead_nodes.count(prof.agg_node) != 0u) {
            continue;
        }
        std::unordered_map<std::string, std::vector<size_t>>::iterator it =
            domain_buckets.find(prof.domain_key);
        if (it == domain_buckets.end()) {
            domain_order.push_back(prof.domain_key);
            domain_buckets[prof.domain_key].push_back(i);
        } else {
            it->second.push_back(i);
        }
    }

    for (size_t d = 0u; d < domain_order.size(); ++d) {
        const std::vector<size_t> &bucket = domain_buckets[domain_order[d]];
        if (bucket.size() < 2u) {
            continue;
        }

        // Order candidate consumers from finer-to-coarser so multi-level rollups
        // (e.g., GROUP BY (a,b) -> GROUP BY (a) -> global ()) chain cleanly.
        std::vector<size_t> consumer_order = bucket;
        std::sort(consumer_order.begin(), consumer_order.end(),
                  [&agg_profiles](size_t lhs, size_t rhs) {
                      const size_t lg = agg_profiles[lhs].canon_groups.size();
                      const size_t rg = agg_profiles[rhs].canon_groups.size();
                      if (lg != rg) {
                          return lg > rg;
                      }
                      return lhs < rhs;
                  });

        for (size_t ci = 0u; ci < consumer_order.size(); ++ci) {
            const size_t c_idx = consumer_order[ci];
            const AggSubsumptionProfile &c_prof = agg_profiles[c_idx];
            if (dead_nodes.count(c_prof.agg_node) != 0u ||
                bound_nodes.count(c_prof.agg_node) != 0u) {
                continue;
            }

            size_t best_p_idx = agg_profiles.size();
            size_t best_p_groups = 0u;
            int best_p_rank = -1;
            std::vector<size_t> best_group_cols;
            std::vector<RollupAggSpec> best_agg_ops;

            for (size_t pi = 0u; pi < bucket.size(); ++pi) {
                const size_t p_idx = bucket[pi];
                if (p_idx == c_idx) {
                    continue;
                }
                const AggSubsumptionProfile &p_prof = agg_profiles[p_idx];
                if (dead_nodes.count(p_prof.agg_node) != 0u) {
                    continue;
                }
                if (p_prof.canon_groups.size() <= c_prof.canon_groups.size()) {
                    continue;
                }
                if (IsNodeDescendantOf(p_prof.agg_node, c_prof.agg_node, 0) ||
                    IsNodeDescendantOf(c_prof.agg_node, p_prof.agg_node, 0)) {
                    continue;
                }

                // Prefer smallest producer group count; tie-break toward already-bound producers.
                int p_rank = 0;
                std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator pbit =
                    summary.bindings.find(p_prof.agg_node);
                if (pbit != summary.bindings.end()) {
                    p_rank = pbit->second.is_rollup_consumer ? 1 : 2;
                    if (pbit->second.superset_template == p_prof.agg_node) {
                        p_rank = 3;
                    }
                }
                if (best_p_idx < agg_profiles.size()) {
                    if (p_prof.canon_groups.size() > best_p_groups) {
                        continue;
                    }
                    if (p_prof.canon_groups.size() == best_p_groups && p_rank <= best_p_rank) {
                        continue;
                    }
                }

                std::vector<size_t> cand_group_cols;
                std::vector<RollupAggSpec> cand_agg_ops;
                if (!TryBuildRollupMapping(c_prof, p_prof, cand_group_cols, cand_agg_ops)) {
                    continue;
                }

                best_p_idx = p_idx;
                best_p_groups = p_prof.canon_groups.size();
                best_p_rank = p_rank;
                best_group_cols = std::move(cand_group_cols);
                best_agg_ops = std::move(cand_agg_ops);
            }

            if (best_p_idx >= agg_profiles.size()) {
                continue;
            }

            const AggSubsumptionProfile &p_prof = agg_profiles[best_p_idx];
            std::unordered_map<const ExecNode *, DagSubtreeBinding>::iterator pbit =
                summary.bindings.find(p_prof.agg_node);
            if (pbit == summary.bindings.end()) {
                DagSubtreeBinding prod_binding;
                prod_binding.group_key =
                    AllocateUniqueProducerGroupKey(p_prof, best_p_idx, used_keys);
                prod_binding.superset_template = nullptr;
                prod_binding.is_rollup_consumer = false;
                prod_binding.rollup_producer = nullptr;
                summary.bindings[p_prof.agg_node] = prod_binding;
                bound_nodes.insert(p_prof.agg_node);
                ++summary.shared_groups;
                summary.shared_consumers += 2u;
            } else {
                if (pbit->second.group_key == 0ULL) {
                    pbit->second.group_key =
                        AllocateUniqueProducerGroupKey(p_prof, best_p_idx, used_keys);
                    ++summary.shared_groups;
                }
                ++summary.shared_consumers;
            }

            DagSubtreeBinding cons_binding;
            cons_binding.group_key = 0ULL;
            cons_binding.superset_template = nullptr;
            cons_binding.is_rollup_consumer = true;
            cons_binding.rollup_group_cols = std::move(best_group_cols);
            cons_binding.rollup_agg_ops = std::move(best_agg_ops);
            cons_binding.rollup_producer = p_prof.agg_node;
            summary.bindings[c_prof.agg_node] = std::move(cons_binding);
            bound_nodes.insert(c_prof.agg_node);
            ++summary.rollup_agg_consumers;
            MarkRollupDescendantsDead(*c_prof.agg_node, dead_nodes);
        }
    }
}

} // namespace tenzza
} // namespace duckdb
