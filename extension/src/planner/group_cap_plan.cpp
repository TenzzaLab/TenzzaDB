// SPDX-License-Identifier: Apache-2.0
// Pure-AST plan analysis and synthetic IR builders for universal bounded
// group-creation cap (`GroupCap`) on unordered LIMIT over DISTINCT / AGGREGATE.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12); ZERO SC-07 tokens.

#include "planner/group_cap_plan.hpp"

#include "abi/column_bridge.hpp"
#include "plan/column_type.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const size_t kMaxGroupCapPeeledProjs = 4u;

bool IsSafeNonThrowingGroupCapExpr(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter()) {
        return false;
    }
    std::string non_binary_coll;
    if (HasNonBinaryVarcharCollationInExpr(expr, non_binary_coll)) {
        return false;
    }
    return !ast_analysis::ExprMayThrowAtRuntimeAst(expr);
}

bool IsValidGroupCapKeyType(const LogicalType &gt) {
    const LogicalTypeId id = gt.id();
    if (id == LogicalTypeId::SQLNULL || id == LogicalTypeId::BIT ||
        id == LogicalTypeId::TIME_TZ || gt.IsNested()) {
        return false;
    }
    std::string non_binary_coll;
    if (HasNonBinaryVarcharCollationInType(gt, non_binary_coll)) {
        return false;
    }
    const ColumnTypeInfo ci = ResolveColumnType(gt);
    if (!ci.Supported()) {
        return false;
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return TryMapLogicalTypeToBridgeDType(gt, dt);
}

bool ValidateDistinctTarget(const ExecNode &target) {
    if (!target.orders.empty()) {
        return false;
    }
    if (target.children.size() != 1u || !target.children[0]) {
        return false;
    }
    const ExecNode &ch = *target.children[0];
    const size_t nout = target.output_bindings.size();
    if (nout == 0u || target.output_types.size() != nout ||
        ch.output_bindings.size() != nout || ch.output_types.size() != nout) {
        return false;
    }
    for (size_t c = 0u; c < nout; ++c) {
        if (target.output_types[c] != ch.output_types[c] ||
            !IsValidGroupCapKeyType(target.output_types[c])) {
            return false;
        }
    }
    if (!target.expressions.empty()) {
        if (target.expressions.size() != nout) {
            return false;
        }
        std::vector<uint8_t> covered(nout, 0u);
        for (size_t i = 0u; i < target.expressions.size(); ++i) {
            if (!target.expressions[i] || !IsSafeNonThrowingGroupCapExpr(*target.expressions[i])) {
                return false;
            }
            size_t slot = 0u;
            if (!ast_analysis::ResolveExprColSlotAst(*target.expressions[i], ch.output_bindings, nout, slot) ||
                covered[slot] != 0u || target.expressions[i]->return_type != ch.output_types[slot]) {
                return false;
            }
            covered[slot] = 1u;
        }
    }
    return true;
}

bool ValidateAggregateTarget(const ExecNode &target) {
    if (target.groups.empty() || target.has_grouping_sets ||
        target.grouping_sets.size() > 1u || !target.grouping_functions.empty() ||
        target.is_scalar_subquery_error_guard) {
        return false;
    }
    if (target.grouping_sets.size() == 1u &&
        target.grouping_sets[0].size() != target.groups.size()) {
        return false;
    }
    if (target.children.size() != 1u || !target.children[0]) {
        return false;
    }
    const size_t nk = target.groups.size();
    const size_t na = target.expressions.size();
    if (target.output_types.size() != nk + na || target.output_bindings.size() != nk + na) {
        return false;
    }
    for (size_t k = 0u; k < nk; ++k) {
        if (!target.groups[k] || !IsSafeNonThrowingGroupCapExpr(*target.groups[k])) {
            return false;
        }
        if (target.groups[k]->return_type != target.output_types[k] ||
            !IsValidGroupCapKeyType(target.groups[k]->return_type)) {
            return false;
        }
    }
    for (size_t a = 0u; a < na; ++a) {
        if (!target.expressions[a] || !IsSafeNonThrowingGroupCapExpr(*target.expressions[a])) {
            return false;
        }
    }
    if (na > 0u) {
        if (!SupportsJoinKeyLayout(TENZZA_JOIN_SEMI, nk, /*has_equi=*/true,
                                   /*has_residual=*/false, /*ordinary_equality=*/false)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool AnalyzeGroupCapLimitPlan(const ExecNode &limit_node, GroupCapPlan &out) {
    out = GroupCapPlan();
    if (limit_node.kind != ExecNodeKind::LIMIT || !limit_node.expressions.empty() ||
        !limit_node.has_limit || limit_node.limit_val <= 0LL ||
        (limit_node.has_offset && limit_node.offset_val < 0LL) ||
        limit_node.children.size() != 1u || !limit_node.children[0]) {
        return false;
    }
    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off = (limit_node.has_offset && limit_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(limit_node.offset_val)
                             : 0ULL;
    if (off > GroupCapPlan::kMaxGroupCap || lim > GroupCapPlan::kMaxGroupCap - off) {
        return false;
    }
    const uint64_t cap = lim + off;
    if (cap == 0ULL || cap > GroupCapPlan::kMaxGroupCap) {
        return false;
    }

    // Peel strictly ExecNodeKind::PROJECTION nodes only (never FILTER/HAVING, ORDER_BY, TOP_N, WINDOW).
    std::vector<const ExecNode *> peeled_projs;
    const ExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
           peeled_projs.size() < kMaxGroupCapPeeledProjs) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i] || !IsSafeNonThrowingGroupCapExpr(*cur->expressions[i])) {
                return false;
            }
        }
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr) {
        return false;
    }

    if (cur->kind == ExecNodeKind::DISTINCT) {
        if (!ValidateDistinctTarget(*cur)) {
            return false;
        }
        out.target = cur;
        out.peeled_projs = std::move(peeled_projs);
        out.limit_val = lim;
        out.offset_val = off;
        out.cap = cap;
        out.is_distinct = true;
        out.zero_agg_mode = true;
        return true;
    }
    if (cur->kind == ExecNodeKind::AGGREGATE) {
        if (!ValidateAggregateTarget(*cur)) {
            return false;
        }
        size_t fixed_keys = 0u, varchar_keys = 0u;
        if (!cur->expressions.empty()) {
            for (size_t k = 0u; k < cur->groups.size(); ++k) {
                TenzzaDType dt = TENZZA_DTYPE_I64;
                if (TryMapLogicalTypeToBridgeDType(cur->groups[k]->return_type, dt)) {
                    if (dt == TENZZA_DTYPE_VARCHAR) ++varchar_keys;
                    else ++fixed_keys;
                }
            }
        }
        out.target = cur;
        out.peeled_projs = std::move(peeled_projs);
        out.limit_val = lim;
        out.offset_val = off;
        out.cap = cap;
        out.is_distinct = false;
        out.zero_agg_mode = cur->expressions.empty();
        out.has_mixed_fixed_varchar_keys =
            fixed_keys > 0u && varchar_keys > 0u &&
            SupportsJoinKeyLayout(TENZZA_JOIN_SEMI, fixed_keys, /*has_equi=*/true,
                                  /*has_residual=*/false, /*ordinary_equality=*/false);
        return true;
    }
    return false;
}

ExecNode BuildGroupCapSeedDistinctNode(const ExecNode &target, bool from_seed_keys) {
    ExecNode out;
    out.kind = ExecNodeKind::AGGREGATE;
    out.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    out.group_index = (target.kind == ExecNodeKind::AGGREGATE) ? target.group_index : 999800u;
    out.aggregate_index = (target.kind == ExecNodeKind::AGGREGATE) ? target.aggregate_index : 999801u;
    out.phys_plan.execution_tier = target.phys_plan.execution_tier;
    out.phys_plan.agg_dispatch = AggDispatchKind::StandardAgg;
    out.phys_plan.cost_selected = false;

    const size_t nk = (target.kind == ExecNodeKind::DISTINCT) ? target.output_types.size() : target.groups.size();
    out.has_extended_aggs = (nk > TENZZA_AGG_MAX_KEYS);
    out.output_types.reserve(nk);
    out.output_bindings.reserve(nk);
    out.groups.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) {
        out.output_types.push_back(target.output_types[k]);
        out.output_bindings.push_back(target.output_bindings[k]);
    }

    if (from_seed_keys) {
        shared_ptr<ExecNode> schema_child = make_shared_ptr<ExecNode>();
        schema_child->output_types = out.output_types;
        schema_child->output_bindings = out.output_bindings;
        out.children.push_back(std::move(schema_child));
        for (size_t k = 0u; k < nk; ++k) {
            out.groups.push_back(make_uniq<BoundColumnRefExpression>(out.output_types[k], out.output_bindings[k]));
        }
        return out;
    }

    out.children.push_back(target.children[0]);
    if (target.kind == ExecNodeKind::DISTINCT) {
        const ExecNode &ch = *target.children[0];
        for (size_t k = 0u; k < nk; ++k) {
            out.groups.push_back(make_uniq<BoundColumnRefExpression>(ch.output_types[k], ch.output_bindings[k]));
        }
    } else {
        for (size_t k = 0u; k < nk; ++k) {
            out.groups.push_back(target.groups[k]->Copy());
        }
    }
    return out;
}

ExecNode BuildGroupCapSemiJoinNode(const ExecNode &target,
                                   const ExecNode &probe_child,
                                   const ExecNode &seed_node,
                                   bool fixed_keys_only) {
    ExecNode out;
    out.kind = ExecNodeKind::COMPARISON_JOIN;
    out.original_type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
    out.join_type = JoinType::SEMI;
    out.output_types = probe_child.output_types;
    out.output_bindings = probe_child.output_bindings;
    out.left_projection_map.reserve(probe_child.output_bindings.size());
    for (idx_t c = 0u; c < probe_child.output_bindings.size(); ++c) {
        out.left_projection_map.push_back(c);
    }
    out.phys_plan.execution_tier = target.phys_plan.execution_tier;
    out.phys_plan.join_dispatch = JoinDispatchKind::StandardHashJoin;
    out.phys_plan.cost_selected = false;

    const size_t nk = target.groups.size();
    out.join_conditions.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) {
        if (fixed_keys_only) {
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(target.groups[k]->return_type, dt) ||
                dt == TENZZA_DTYPE_VARCHAR) {
                continue;
            }
        }
        ExecJoinCondSpec cond;
        cond.comparison = ExpressionType::COMPARE_NOT_DISTINCT_FROM;
        cond.left = target.groups[k]->Copy();
        cond.right = make_uniq<BoundColumnRefExpression>(seed_node.output_types[k], seed_node.output_bindings[k]);
        out.join_conditions.push_back(std::move(cond));
    }
    return out;
}

bool GroupCapLinearChainMayThrow(const ExecNode &leaf,
                                 const std::vector<const ExecNode *> &ops) {
    for (size_t e = 0u; e < leaf.expressions.size(); ++e) {
        if (leaf.expressions[e] && ast_analysis::ExprMayThrowAtRuntimeAst(*leaf.expressions[e])) {
            return true;
        }
    }
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (!ops[i]) {
            continue;
        }
        for (size_t e = 0u; e < ops[i]->expressions.size(); ++e) {
            if (ops[i]->expressions[e] &&
                ast_analysis::ExprMayThrowAtRuntimeAst(*ops[i]->expressions[e])) {
                return true;
            }
        }
    }
    return false;
}

} // namespace tenzza
} // namespace duckdb
