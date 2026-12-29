// SPDX-License-Identifier: Apache-2.0
// Logical Rule 10: FunctionalDependencyStrip
// Provably sound relational-algebra functional dependency normalization on
// LogicalAggregate: strips group keys that are duplicates or deterministic,
// binary-collated derivations f(k_1, ..., k_m) over discrete exact-equality
// base group keys (either inline or unwrapped 1 layer through a child
// LogicalProjection), prunes now-dead slots from the child LogicalProjection,
// and reconstructs exact original output schema & column order in a fresh
// wrapper LogicalProjection directly above the LogicalAggregate.
// Strict -std=c++11; ZERO executor/ or planner/ includes; SC-07 & SC-08 clean.

#include "optimizer/logical/logical_pass_manager.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxFdWalkDepth = 128;
static const int kMaxFdExprDepth = 64;

struct BindingKeyHash {
    size_t operator()(const ColumnBinding &b) const {
        const uint64_t h1 = static_cast<uint64_t>(b.table_index) * 11400714819323198485ULL;
        const uint64_t h2 = static_cast<uint64_t>(b.column_index) * 14029467366897019727ULL;
        return static_cast<size_t>(h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2)));
    }
};

struct BaseKeyInfo {
    size_t owner_old_g;
    LogicalType type;
};

typedef std::unordered_map<ColumnBinding, BaseKeyInfo, BindingKeyHash> BaseKeyMap;
typedef std::unordered_map<ColumnBinding, ColumnBinding, BindingKeyHash> BindingRemapMap;
typedef std::unordered_map<ColumnBinding, const Expression *, BindingKeyHash> ChildProjExprMap;
typedef std::vector<std::pair<BoundColumnRefExpression *, ColumnBinding>> RemappedRefLog;

// Discrete exact-equality base group key types only.
// Explicitly excludes FLOAT/DOUBLE (-0.0/+0.0 group equal yet diverge under ops),
// TIME_TZ (distinct offsets group equal yet diverge under EXTRACT/CAST),
// INTERVAL, nested types, and non-binary VARCHAR collations.
bool IsValidFdBaseType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::UUID:
        return true;
    case LogicalTypeId::VARCHAR:
        return IsBinaryVarcharType(t);
    default:
        return false;
    }
}

bool IsDisallowedFdFunctionName(const std::string &cname) {
    return cname == "error" || cname == "random" || cname == "setseed" || cname == "uuid" ||
           cname == "gen_random_uuid" || cname == "now" || cname == "current_timestamp" ||
           cname == "get_current_timestamp" || cname == "transaction_timestamp" ||
           cname == "nextval" || cname == "currval";
}

bool ExprHasUnsafeRefFd(const Expression &expr, int depth) {
    if (depth > kMaxFdExprDepth) {
        return true;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        return expr.Cast<BoundColumnRefExpression>().depth != 0;
    }
    bool bad = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!bad && ExprHasUnsafeRefFd(child, depth + 1)) {
            bad = true;
        }
    });
    return bad;
}

bool OperatorHasUnsafeRefsFd(LogicalOperator &op) {
    if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        op.type == LogicalOperatorType::LOGICAL_EXTENSION_OPERATOR ||
        op.type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE ||
        op.type == LogicalOperatorType::LOGICAL_INSERT ||
        op.type == LogicalOperatorType::LOGICAL_CREATE_INDEX) {
        return true;
    }
    bool bad = false;
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (!bad && expr_ptr != nullptr && *expr_ptr && ExprHasUnsafeRefFd(**expr_ptr, 0)) {
            bad = true;
        }
    });
    return bad;
}

bool AncestorHasUnsafeRefs(const std::vector<LogicalOperator *> &ancestors) {
    for (size_t i = 0u; i < ancestors.size(); ++i) {
        if (ancestors[i] == nullptr || OperatorHasUnsafeRefsFd(*ancestors[i])) {
            return true;
        }
    }
    return false;
}

bool AncestorHasShortCircuitLimit(const std::vector<LogicalOperator *> &ancestors) {
    for (size_t i = ancestors.size(); i > 0u; --i) {
        const LogicalOperator *anc = ancestors[i - 1u];
        if (anc == nullptr) {
            return true;
        }
        switch (anc->type) {
        case LogicalOperatorType::LOGICAL_ORDER_BY:
        case LogicalOperatorType::LOGICAL_TOP_N:
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_WINDOW:
            // Full pipeline breaker consumes all rows before emitting row 0.
            return false;
        case LogicalOperatorType::LOGICAL_LIMIT:
        case LogicalOperatorType::LOGICAL_SAMPLE:
            return true;
        default:
            break;
        }
    }
    return false;
}

bool ValidateDependentFdExpr(const Expression &expr,
                             const BaseKeyMap &g_base,
                             bool &referenced_any_base,
                             int depth) {
    if (depth > kMaxFdExprDepth) {
        return false;
    }
    if (expr.IsVolatile() || expr.HasSubquery() || expr.HasParameter()) {
        return false;
    }
    if (expr.return_type.id() == LogicalTypeId::INVALID) {
        return false;
    }
    if (expr.return_type.id() == LogicalTypeId::VARCHAR &&
        !IsBinaryVarcharType(expr.return_type)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_PARAMETER || cls == ExpressionClass::BOUND_DEFAULT ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth != 0) {
            return false;
        }
        BaseKeyMap::const_iterator it = g_base.find(ref.binding);
        if (it == g_base.end() || ref.return_type != it->second.type) {
            return false;
        }
        referenced_any_base = true;
        return true;
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        if (IsDisallowedFdFunctionName(CanonicalFuncName(fn))) {
            return false;
        }
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(
        const_cast<Expression &>(expr), [&](unique_ptr<Expression> &child) {
            if (!ok || !child) {
                ok = false;
                return;
            }
            if (!ValidateDependentFdExpr(*child, g_base, referenced_any_base, depth + 1)) {
                ok = false;
            }
        });
    return ok;
}

void RewriteBaseRefsInExpr(Expression &expr,
                           const BaseKeyMap &g_base,
                           idx_t agg_group_index,
                           const std::vector<idx_t> &old_to_new_group) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth == 0) {
            BaseKeyMap::const_iterator it = g_base.find(ref.binding);
            if (it != g_base.end()) {
                ref.binding = ColumnBinding(agg_group_index, old_to_new_group[it->second.owner_old_g]);
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
        RewriteBaseRefsInExpr(child, g_base, agg_group_index, old_to_new_group);
    });
}

void MarkChildProjRefsInExpr(const Expression &expr,
                             idx_t cproj_tbl_idx,
                             std::vector<uint8_t> &used_flags) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth == 0 && ref.binding.table_index == cproj_tbl_idx &&
            ref.binding.column_index < used_flags.size()) {
            used_flags[static_cast<size_t>(ref.binding.column_index)] = 1u;
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        MarkChildProjRefsInExpr(child, cproj_tbl_idx, used_flags);
    });
}

void RemapBindingsInExprFd(Expression &expr,
                           const BindingRemapMap &remap,
                           RemappedRefLog *log_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth == 0) {
            BindingRemapMap::const_iterator it = remap.find(ref.binding);
            if (it != remap.end()) {
                if (log_out != nullptr) {
                    log_out->push_back(std::make_pair(&ref, ref.binding));
                }
                ref.binding = it->second;
            }
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
        RemapBindingsInExprFd(child, remap, log_out);
    });
}

void RemapBindingsOutsideNode(LogicalOperator &op,
                              const LogicalOperator *skip_node,
                              const BindingRemapMap &remap,
                              RemappedRefLog &log_out,
                              int depth) {
    if (&op == skip_node || depth > kMaxFdWalkDepth) {
        return;
    }
    LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression> *expr_ptr) {
        if (expr_ptr != nullptr && *expr_ptr) {
            RemapBindingsInExprFd(**expr_ptr, remap, &log_out);
        }
    });
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c]) {
            RemapBindingsOutsideNode(*op.children[c], skip_node, remap, log_out, depth + 1);
        }
    }
}

void CollectMaxTableIndex(LogicalOperator &op, idx_t &max_idx, int depth) {
    if (depth > kMaxFdWalkDepth) {
        return;
    }
    const vector<idx_t> tidxs = op.GetTableIndex();
    for (size_t i = 0u; i < tidxs.size(); ++i) {
        if (tidxs[i] != DConstants::INVALID_INDEX && tidxs[i] > max_idx) {
            max_idx = tidxs[i];
        }
    }
    const vector<ColumnBinding> cbs = op.GetColumnBindings();
    for (size_t i = 0u; i < cbs.size(); ++i) {
        if (cbs[i].table_index != DConstants::INVALID_INDEX && cbs[i].table_index > max_idx) {
            max_idx = cbs[i].table_index;
        }
    }
    for (size_t c = 0u; c < op.children.size(); ++c) {
        if (op.children[c]) {
            CollectMaxTableIndex(*op.children[c], max_idx, depth + 1);
        }
    }
}

bool ApplyFdStripToAggregate(unique_ptr<LogicalOperator> &root,
                             unique_ptr<LogicalOperator> &node,
                             const std::vector<LogicalOperator *> &ancestors,
                             uint32_t &stripped_out) {
    if (!node || node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        return false;
    }
    LogicalAggregate &agg = node->Cast<LogicalAggregate>();
    const size_t orig_G = agg.groups.size();
    const size_t orig_A = agg.expressions.size();
    if (orig_G < 2u || agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() ||
        agg.children.size() != 1u || !agg.children[0] ||
        agg.group_index == DConstants::INVALID_INDEX ||
        agg.aggregate_index == DConstants::INVALID_INDEX ||
        agg.group_index == agg.aggregate_index) {
        return false;
    }
    if (agg.grouping_sets.size() == 1u) {
        if (agg.grouping_sets[0].size() != orig_G) {
            return false;
        }
        for (GroupingSet::const_iterator it = agg.grouping_sets[0].begin();
             it != agg.grouping_sets[0].end(); ++it) {
            if (*it >= orig_G) {
                return false;
            }
        }
    }
    if (OperatorHasUnsafeRefsFd(agg) || AncestorHasUnsafeRefs(ancestors)) {
        return false;
    }

    // Optional 1-layer deterministic binding map over direct child LogicalProjection.
    LogicalProjection *cproj = nullptr;
    ChildProjExprMap cproj_det_map;
    if (agg.children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
        agg.children[0]->children.size() == 1u && agg.children[0]->children[0] &&
        !OperatorHasUnsafeRefsFd(*agg.children[0])) {
        cproj = &agg.children[0]->Cast<LogicalProjection>();
        cproj_det_map.reserve(cproj->expressions.size());
        for (size_t s = 0u; s < cproj->expressions.size(); ++s) {
            const Expression *ce = cproj->expressions[s].get();
            if (ce == nullptr) {
                cproj = nullptr;
                cproj_det_map.clear();
                break;
            }
            if (!ce->IsVolatile() && !ce->HasSubquery() && !ce->HasParameter() &&
                !ExprHasUnsafeRefFd(*ce, 0)) {
                cproj_det_map[ColumnBinding(cproj->table_index, static_cast<idx_t>(s))] = ce;
            }
        }
    }

    auto resolve_group_expr = [&](const Expression &gexpr) -> const Expression * {
        if (cproj != nullptr && gexpr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = gexpr.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                ChildProjExprMap::const_iterator it = cproj_det_map.find(cr.binding);
                if (it != cproj_det_map.end() && it->second->return_type == cr.return_type) {
                    return it->second;
                }
            }
        }
        return &gexpr;
    };

    // Pass 1: collect discrete / binary-collated bare column-ref determinant base keys
    // (inline or unwrapped via child LogicalProjection), deduplicating repeats.
    BaseKeyMap g_base;
    std::vector<uint8_t> is_stripped(orig_G, 0u);
    std::vector<const Expression *> dep_resolved(orig_G, nullptr);

    for (size_t g = 0u; g < orig_G; ++g) {
        if (!agg.groups[g]) {
            return false;
        }
        const Expression *resolved = resolve_group_expr(*agg.groups[g]);
        if (resolved->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        const BoundColumnRefExpression &base_ref = resolved->Cast<BoundColumnRefExpression>();
        if (base_ref.depth != 0 || !IsValidFdBaseType(base_ref.return_type) ||
            base_ref.return_type != agg.groups[g]->return_type) {
            continue;
        }
        BaseKeyMap::const_iterator it = g_base.find(base_ref.binding);
        if (it == g_base.end()) {
            BaseKeyInfo info;
            info.owner_old_g = g;
            info.type = base_ref.return_type;
            g_base[base_ref.binding] = info;
            if (agg.groups[g]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &raw_ref =
                    agg.groups[g]->Cast<BoundColumnRefExpression>();
                if (raw_ref.depth == 0 && raw_ref.binding != base_ref.binding &&
                    raw_ref.return_type == base_ref.return_type) {
                    g_base[raw_ref.binding] = info;
                }
            }
        } else if (it->second.type == base_ref.return_type) {
            is_stripped[g] = 1u;
            dep_resolved[g] = resolved;
            if (agg.groups[g]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &raw_ref =
                    agg.groups[g]->Cast<BoundColumnRefExpression>();
                if (raw_ref.depth == 0 && raw_ref.binding != base_ref.binding &&
                    raw_ref.return_type == it->second.type &&
                    g_base.find(raw_ref.binding) == g_base.end()) {
                    g_base[raw_ref.binding] = it->second;
                }
            }
        }
    }
    if (g_base.empty()) {
        return false;
    }

    // Pass 2: strip deterministic derivations referencing a non-empty subset of G_base.
    // Decline Pass-2 derived-expression hoisting underneath a short-circuiting
    // LOGICAL_LIMIT / LOGICAL_SAMPLE (with no intervening full pipeline breaker),
    // keeping Pass-1 duplicate bare BoundColumnRefExpression stripping only so
    // streaming LIMIT pull paths can never suppress throws on unpulled groups.
    const bool has_short_circuit_limit_ancestor = AncestorHasShortCircuitLimit(ancestors);
    if (!has_short_circuit_limit_ancestor) {
        for (size_t g = 0u; g < orig_G; ++g) {
            if (is_stripped[g] != 0u) {
                continue;
            }
            const Expression *resolved = resolve_group_expr(*agg.groups[g]);
            if (resolved->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                continue;
            }
            if (resolved->return_type != agg.groups[g]->return_type) {
                continue;
            }
            bool referenced_any = false;
            if (ValidateDependentFdExpr(*resolved, g_base, referenced_any, 0) && referenced_any) {
                is_stripped[g] = 1u;
                dep_resolved[g] = resolved;
            }
        }
    }

    std::vector<size_t> kept_indices;
    std::vector<idx_t> old_to_new_group(orig_G, DConstants::INVALID_INDEX);
    uint32_t local_stripped = 0u;
    for (size_t g = 0u; g < orig_G; ++g) {
        if (is_stripped[g] != 0u) {
            ++local_stripped;
        } else {
            old_to_new_group[g] = static_cast<idx_t>(kept_indices.size());
            kept_indices.push_back(g);
        }
    }
    if (local_stripped == 0u || kept_indices.empty()) {
        return false;
    }

    idx_t max_tbl_idx = 0;
    CollectMaxTableIndex(*root, max_tbl_idx, 0);
    if (max_tbl_idx >= DConstants::INVALID_INDEX - 1) {
        return false;
    }
    const idx_t fresh_tbl_idx = max_tbl_idx + 1;

    // Build wrapper LogicalProjection expressions preserving exact output order & arity.
    vector<unique_ptr<Expression>> proj_exprs;
    proj_exprs.reserve(orig_G + orig_A);
    for (size_t g = 0u; g < orig_G; ++g) {
        if (is_stripped[g] == 0u) {
            proj_exprs.push_back(make_uniq<BoundColumnRefExpression>(
                agg.groups[g]->alias, agg.groups[g]->return_type,
                ColumnBinding(agg.group_index, old_to_new_group[g])));
        } else {
            unique_ptr<Expression> dep = dep_resolved[g]->Copy();
            RewriteBaseRefsInExpr(*dep, g_base, agg.group_index, old_to_new_group);
            if (!agg.groups[g]->alias.empty()) {
                dep->alias = agg.groups[g]->alias;
            }
            proj_exprs.push_back(std::move(dep));
        }
    }
    for (size_t a = 0u; a < orig_A; ++a) {
        if (!agg.expressions[a]) {
            return false;
        }
        proj_exprs.push_back(make_uniq<BoundColumnRefExpression>(
            agg.expressions[a]->alias, agg.expressions[a]->return_type,
            ColumnBinding(agg.aggregate_index, static_cast<idx_t>(a))));
    }

    // Prepare compacted agg.groups, agg.group_stats, and cproj dead-slot compaction.
    vector<unique_ptr<Expression>> new_groups;
    new_groups.reserve(kept_indices.size());
    for (size_t i = 0u; i < kept_indices.size(); ++i) {
        new_groups.push_back(agg.groups[kept_indices[i]]->Copy());
    }

    vector<unique_ptr<BaseStatistics>> new_group_stats;
    if (agg.group_stats.size() == orig_G) {
        new_group_stats.reserve(kept_indices.size());
        for (size_t i = 0u; i < kept_indices.size(); ++i) {
            const BaseStatistics *st = agg.group_stats[kept_indices[i]].get();
            new_group_stats.push_back(st != nullptr ? st->ToUnique() : nullptr);
        }
    }

    bool do_prune_cproj = false;
    vector<unique_ptr<Expression>> saved_cproj_exprs;
    BindingRemapMap cproj_remap;
    if (cproj != nullptr && !cproj->expressions.empty()) {
        const size_t n_cproj = cproj->expressions.size();
        std::vector<uint8_t> used_by_stripped(n_cproj, 0u);
        std::vector<uint8_t> used_by_kept(n_cproj, 0u);
        for (size_t g = 0u; g < orig_G; ++g) {
            MarkChildProjRefsInExpr(*agg.groups[g], cproj->table_index,
                                    is_stripped[g] != 0u ? used_by_stripped : used_by_kept);
        }
        for (size_t a = 0u; a < orig_A; ++a) {
            MarkChildProjRefsInExpr(*agg.expressions[a], cproj->table_index, used_by_kept);
        }
        std::vector<size_t> kept_cproj_slots;
        kept_cproj_slots.reserve(n_cproj);
        for (size_t s = 0u; s < n_cproj; ++s) {
            if (used_by_stripped[s] != 0u && used_by_kept[s] == 0u) {
                continue;
            }
            kept_cproj_slots.push_back(s);
        }
        if (!kept_cproj_slots.empty() && kept_cproj_slots.size() < n_cproj) {
            do_prune_cproj = true;
            vector<unique_ptr<Expression>> new_cproj_exprs;
            new_cproj_exprs.reserve(kept_cproj_slots.size());
            for (size_t ns = 0u; ns < kept_cproj_slots.size(); ++ns) {
                const size_t os = kept_cproj_slots[ns];
                cproj_remap[ColumnBinding(cproj->table_index, static_cast<idx_t>(os))] =
                    ColumnBinding(cproj->table_index, static_cast<idx_t>(ns));
                new_cproj_exprs.push_back(cproj->expressions[os]->Copy());
            }
            saved_cproj_exprs.swap(cproj->expressions);
            cproj->expressions.swap(new_cproj_exprs);
            cproj->types.clear();
            cproj->ResolveOperatorTypes();
        }
    }

    RemappedRefLog remapped_agg_expr_refs;
    if (do_prune_cproj) {
        for (size_t i = 0u; i < new_groups.size(); ++i) {
            RemapBindingsInExprFd(*new_groups[i], cproj_remap, nullptr);
        }
        for (size_t a = 0u; a < orig_A; ++a) {
            RemapBindingsInExprFd(*agg.expressions[a], cproj_remap, &remapped_agg_expr_refs);
        }
    }

    // Apply aggregate group compaction and wrap with fresh LogicalProjection.
    vector<unique_ptr<Expression>> saved_groups;
    saved_groups.swap(agg.groups);
    agg.groups.swap(new_groups);

    vector<unique_ptr<BaseStatistics>> saved_group_stats;
    saved_group_stats.swap(agg.group_stats);
    agg.group_stats.swap(new_group_stats);

    vector<GroupingSet> saved_grouping_sets = agg.grouping_sets;
    if (agg.grouping_sets.size() == 1u) {
        GroupingSet compacted_gs;
        for (idx_t i = 0; i < static_cast<idx_t>(kept_indices.size()); ++i) {
            compacted_gs.insert(i);
        }
        agg.grouping_sets[0] = std::move(compacted_gs);
    }

    const idx_t old_group_idx = agg.group_index;
    const idx_t old_agg_idx = agg.aggregate_index;
    const bool had_est_card = agg.has_estimated_cardinality;
    const idx_t est_card = agg.estimated_cardinality;

    agg.types.clear();
    agg.ResolveOperatorTypes();

    auto new_proj = make_uniq<LogicalProjection>(fresh_tbl_idx, std::move(proj_exprs));
    if (had_est_card) {
        new_proj->SetEstimatedCardinality(est_card);
    }
    new_proj->children.push_back(std::move(node));
    new_proj->ResolveOperatorTypes();
    node = std::move(new_proj);

    BindingRemapMap ancestor_remap;
    ancestor_remap.reserve(orig_G + orig_A);
    for (size_t g = 0u; g < orig_G; ++g) {
        ancestor_remap[ColumnBinding(old_group_idx, static_cast<idx_t>(g))] =
            ColumnBinding(fresh_tbl_idx, static_cast<idx_t>(g));
    }
    for (size_t a = 0u; a < orig_A; ++a) {
        ancestor_remap[ColumnBinding(old_agg_idx, static_cast<idx_t>(a))] =
            ColumnBinding(fresh_tbl_idx, static_cast<idx_t>(orig_G + a));
    }

    RemappedRefLog remapped_ancestor_refs;
    RemapBindingsOutsideNode(*root, node.get(), ancestor_remap, remapped_ancestor_refs, 0);

    // Fail-closed invariant verification with exact rollback on any violation.
    bool inv_ok = true;
    try {
        root->ResolveOperatorTypes();
        VerifyLogicalPlanInvariants(*root, "FunctionalDependencyStrip");
    } catch (const Exception &) {
        inv_ok = false;
    }
    if (!inv_ok) {
        for (size_t i = 0u; i < remapped_ancestor_refs.size(); ++i) {
            remapped_ancestor_refs[i].first->binding = remapped_ancestor_refs[i].second;
        }
        unique_ptr<LogicalOperator> unwrapped_agg = std::move(node->children[0]);
        node = std::move(unwrapped_agg);
        LogicalAggregate &restored_agg = node->Cast<LogicalAggregate>();
        restored_agg.groups.swap(saved_groups);
        restored_agg.group_stats.swap(saved_group_stats);
        restored_agg.grouping_sets = std::move(saved_grouping_sets);
        for (size_t i = 0u; i < remapped_agg_expr_refs.size(); ++i) {
            remapped_agg_expr_refs[i].first->binding = remapped_agg_expr_refs[i].second;
        }
        if (do_prune_cproj && cproj != nullptr) {
            cproj->expressions.swap(saved_cproj_exprs);
            cproj->types.clear();
            cproj->ResolveOperatorTypes();
        }
        root->ResolveOperatorTypes();
        return false;
    }

    stripped_out += local_stripped;
    return true;
}

bool WalkAndApplyFdStrip(unique_ptr<LogicalOperator> &root,
                         unique_ptr<LogicalOperator> &node,
                         std::vector<LogicalOperator *> &ancestors,
                         uint32_t &stripped_out,
                         int depth) {
    if (!node || depth > kMaxFdWalkDepth) {
        return false;
    }
    bool changed = false;
    ancestors.push_back(node.get());
    for (size_t c = 0u; c < node->children.size(); ++c) {
        if (node->children[c] &&
            WalkAndApplyFdStrip(root, node->children[c], ancestors, stripped_out, depth + 1)) {
            changed = true;
        }
    }
    ancestors.pop_back();

    if (node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY &&
        ApplyFdStripToAggregate(root, node, ancestors, stripped_out)) {
        changed = true;
    }
    return changed;
}

class FunctionalDependencyStripRule : public LogicalRule {
public:
    explicit FunctionalDependencyStripRule(uint32_t *stripped_out)
        : stripped_out_(stripped_out) {}

    const char *Name() const override {
        return "FunctionalDependencyStrip";
    }

    bool Apply(ClientContext & /*context*/, unique_ptr<LogicalOperator> &plan) const override {
        if (!plan) {
            return false;
        }
        uint32_t local_stripped = 0u;
        std::vector<LogicalOperator *> ancestors;
        const bool changed = WalkAndApplyFdStrip(plan, plan, ancestors, local_stripped, 0);
        if (stripped_out_ != nullptr) {
            *stripped_out_ += local_stripped;
        }
        if (changed && plan) {
            plan->ResolveOperatorTypes();
        }
        return changed;
    }

private:
    uint32_t *stripped_out_;
};

} // namespace

unique_ptr<LogicalRule> MakeFunctionalDependencyStripRule(uint32_t *stripped_out) {
    return make_uniq<FunctionalDependencyStripRule>(stripped_out);
}

} // namespace tenzza
} // namespace duckdb
