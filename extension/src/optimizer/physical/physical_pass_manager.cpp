// SPDX-License-Identifier: Apache-2.0
// Post-GPU Rule-Based Physical Optimizer PassManager & Release-Active
// VerifyPhysicalPlanInvariants().
// Strict -std=c++11; ZERO executor/ includes.

#include "optimizer/physical/physical_pass_manager.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "common/error_and_cancel.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxPhysicalVerifyDepth = 256;

uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

void AppendUniqueName(std::vector<std::string> &dst, const std::string &name) {
    if (name.empty()) {
        return;
    }
    for (size_t i = 0u; i < dst.size(); ++i) {
        if (dst[i] == name) {
            return;
        }
    }
    dst.push_back(name);
}

bool IsRuleDisabledInList(const std::vector<std::string> &disabled, const char *rule_name) {
    if (disabled.empty() || rule_name == nullptr || rule_name[0] == '\0') {
        return false;
    }
    const std::string target(rule_name);
    if (std::binary_search(disabled.begin(), disabled.end(), target)) {
        return true;
    }
    for (size_t i = 0u; i < disabled.size(); ++i) {
        if (StringUtil::CIEquals(disabled[i], target)) {
            return true;
        }
    }
    return false;
}

std::string ExecNodeKindLabel(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::SEQ_SCAN: return "SEQ_SCAN";
    case ExecNodeKind::DIRECT_STORAGE_SCAN: return "DIRECT_STORAGE_SCAN";
    case ExecNodeKind::CHUNK_GET: return "CHUNK_GET";
    case ExecNodeKind::DUMMY_SCAN: return "DUMMY_SCAN";
    case ExecNodeKind::EMPTY_RESULT: return "EMPTY_RESULT";
    case ExecNodeKind::FILTER: return "FILTER";
    case ExecNodeKind::PROJECTION: return "PROJECTION";
    case ExecNodeKind::AGGREGATE: return "AGGREGATE";
    case ExecNodeKind::COMPARISON_JOIN: return "COMPARISON_JOIN";
    case ExecNodeKind::ANY_JOIN: return "ANY_JOIN";
    case ExecNodeKind::CROSS_PRODUCT: return "CROSS_PRODUCT";
    case ExecNodeKind::DELIM_JOIN: return "DELIM_JOIN";
    case ExecNodeKind::DELIM_GET: return "DELIM_GET";
    case ExecNodeKind::MATERIALIZED_CTE: return "MATERIALIZED_CTE";
    case ExecNodeKind::CTE_REF: return "CTE_REF";
    case ExecNodeKind::ORDER_BY: return "ORDER_BY";
    case ExecNodeKind::TOP_N: return "TOP_N";
    case ExecNodeKind::LIMIT: return "LIMIT";
    case ExecNodeKind::DISTINCT: return "DISTINCT";
    case ExecNodeKind::WINDOW: return "WINDOW";
    case ExecNodeKind::SET_OP: return "SET_OP";
    case ExecNodeKind::EXPRESSION_GET: return "EXPRESSION_GET";
    case ExecNodeKind::ASOF_JOIN: return "ASOF_JOIN";
    }
    return "UNKNOWN";
}

bool IsLeafScanNode(ExecNodeKind kind) {
    switch (kind) {
    case ExecNodeKind::SEQ_SCAN:
    case ExecNodeKind::DIRECT_STORAGE_SCAN:
    case ExecNodeKind::CHUNK_GET:
    case ExecNodeKind::EXPRESSION_GET:
    case ExecNodeKind::DUMMY_SCAN:
    case ExecNodeKind::EMPTY_RESULT:
    case ExecNodeKind::DELIM_GET:
    case ExecNodeKind::CTE_REF:
        return true;
    default:
        return false;
    }
}

typedef std::unordered_map<uint64_t, LogicalTypeId> BindingTypeMap;

void CollectNodeOutputBindings(const ExecNode &node, BindingTypeMap &out_map) {
    const size_t n = std::min<size_t>(node.output_bindings.size(), node.output_types.size());
    for (size_t i = 0u; i < n; ++i) {
        out_map[PackBindingKey(node.output_bindings[i])] = node.output_types[i].id();
    }
}

void VerifyExprBindingsAndTypes(const Expression &expr,
                                const BindingTypeMap &scope,
                                const std::string &rname,
                                const std::string &op_label,
                                bool inside_lambda,
                                int expr_depth) {
    if (expr_depth > 256) {
        ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                    "expression nesting depth exceeded 256 in " + op_label);
    }
    if (expr.return_type.id() == LogicalTypeId::INVALID) {
        ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                    "expression in " + op_label +
                                        " has LogicalTypeId::INVALID return_type");
    }

    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF) {
        inside_lambda = true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth == 0 && !inside_lambda &&
            ref.binding.table_index != DConstants::INVALID_INDEX) {
            const uint64_t key = PackBindingKey(ref.binding);
            BindingTypeMap::const_iterator it = scope.find(key);
            if (it == scope.end()) {
                std::ostringstream oss;
                oss << "unresolved BoundColumnRefExpression (" << ref.binding.table_index << "."
                    << ref.binding.column_index << ") in " << op_label;
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
            }
            if (it->second != ref.return_type.id()) {
                std::ostringstream oss;
                oss << "BoundColumnRefExpression (" << ref.binding.table_index << "."
                    << ref.binding.column_index << ") LogicalTypeId mismatch in " << op_label;
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
            }
        }
    }

    ExpressionIterator::EnumerateChildren(
        const_cast<Expression &>(expr), [&](unique_ptr<Expression> &child) {
            if (!child) {
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                            "null child expression pointer inside " + op_label);
            }
            VerifyExprBindingsAndTypes(*child, scope, rname, op_label, inside_lambda,
                                       expr_depth + 1);
        });
}

void VerifyNodeBottomUp(const ExecNode &node, const std::string &rname, int depth) {
    if (depth > kMaxPhysicalVerifyDepth) {
        ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                    "ExecNode tree nesting depth exceeded 256");
    }
    const std::string op_label = ExecNodeKindLabel(node.kind);

    // 1. Structural child null-safety + bottom-up recursion.
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (!node.children[c]) {
            std::ostringstream oss;
            oss << "null child pointer at index " << c << " in " << op_label;
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
        }
        VerifyNodeBottomUp(*node.children[c], rname, depth + 1);
    }

    // 2. Output schema consistency (`output_bindings.size() == output_types.size()`, no INVALID).
    if (node.output_bindings.size() != node.output_types.size()) {
        std::ostringstream oss;
        oss << "output_bindings.size()=" << node.output_bindings.size()
            << " != output_types.size()=" << node.output_types.size() << " in " << op_label;
        ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
    }
    for (size_t i = 0u; i < node.output_types.size(); ++i) {
        if (node.output_types[i].id() == LogicalTypeId::INVALID) {
            std::ostringstream oss;
            oss << "output_types[" << i << "] is LogicalTypeId::INVALID in " << op_label;
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
        }
    }

    // 3. Direct child binding resolution & LogicalTypeId verification for depth==0 refs.
    BindingTypeMap combined_scope;
    if (IsLeafScanNode(node.kind)) {
        // Leaf scan expressions (if any) resolve against the leaf's own output bindings.
        CollectNodeOutputBindings(node, combined_scope);
    } else {
        for (size_t c = 0u; c < node.children.size(); ++c) {
            CollectNodeOutputBindings(*node.children[c], combined_scope);
        }
    }

    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            // DuckDB LIMIT ... OFFSET <expr> uses a null sentinel at expressions[0]
            // when a dynamic offset expression is present without a dynamic limit expression.
            if (node.kind == ExecNodeKind::LIMIT && i == 0u && node.expressions.size() >= 2u) {
                continue;
            }
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                        "null expression in expressions[] of " + op_label);
        }
        VerifyExprBindingsAndTypes(*node.expressions[i], combined_scope, rname, op_label, false, 0);
    }
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (!node.groups[g]) {
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                        "null expression in groups[] of " + op_label);
        }
        VerifyExprBindingsAndTypes(*node.groups[g], combined_scope, rname, op_label, false, 0);
    }
    for (size_t o = 0u; o < node.orders.size(); ++o) {
        if (!node.orders[o].expression) {
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname,
                                        "null expression in orders[] of " + op_label);
        }
        VerifyExprBindingsAndTypes(*node.orders[o].expression, combined_scope, rname, op_label,
                                   false, 0);
    }
    if (!node.join_conditions.empty()) {
        BindingTypeMap left_scope;
        BindingTypeMap right_scope;
        if (!node.delim_flipped && node.children.size() >= 2u) {
            CollectNodeOutputBindings(*node.children[0], left_scope);
            CollectNodeOutputBindings(*node.children[1], right_scope);
        } else {
            left_scope = combined_scope;
            right_scope = combined_scope;
        }
        for (size_t j = 0u; j < node.join_conditions.size(); ++j) {
            if (node.join_conditions[j].left) {
                VerifyExprBindingsAndTypes(*node.join_conditions[j].left, left_scope, rname,
                                           op_label, false, 0);
            }
            if (node.join_conditions[j].right) {
                VerifyExprBindingsAndTypes(*node.join_conditions[j].right, right_scope, rname,
                                           op_label, false, 0);
            }
        }
    }
    if (node.join_predicate) {
        VerifyExprBindingsAndTypes(*node.join_predicate, combined_scope, rname, op_label, false, 0);
    }

    // 4. `opt_dict_output_mask` invariant: only bits < output_types.size() with binary VARCHAR.
    if (node.opt_dict_output_mask != 0ULL) {
        for (size_t k = 0u; k < 64u; ++k) {
            if ((node.opt_dict_output_mask & (1ULL << k)) == 0ULL) {
                continue;
            }
            if (k >= node.output_types.size()) {
                std::ostringstream oss;
                oss << "opt_dict_output_mask bit " << k << " out of bounds for output_types.size()="
                    << node.output_types.size() << " in " << op_label;
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
            }
            if (node.output_types[k].id() != LogicalTypeId::VARCHAR ||
                !IsBinaryVarcharType(node.output_types[k])) {
                std::ostringstream oss;
                oss << "opt_dict_output_mask bit " << k
                    << " set on non-binary-VARCHAR column (type="
                    << node.output_types[k].ToString() << ") in " << op_label;
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
            }
        }
    }

    // 5. `phys_plan.fd_stripped_group_indices` invariant: all indices < groups.size(),
    //    unique, and strictly leaving at least 1 unstripped key.
    if (!node.phys_plan.fd_stripped_group_indices.empty()) {
        if (node.groups.empty()) {
            ThrowPlanInvariantViolation(
                "VerifyPhysicalPlanInvariants", rname,
                "fd_stripped_group_indices is non-empty on node with empty groups[] in " +
                    op_label);
        }
        std::unordered_set<uint32_t> seen;
        for (size_t i = 0u; i < node.phys_plan.fd_stripped_group_indices.size(); ++i) {
            const uint32_t gidx = node.phys_plan.fd_stripped_group_indices[i];
            if (static_cast<size_t>(gidx) >= node.groups.size()) {
                std::ostringstream oss;
                oss << "fd_stripped_group_indices[" << i << "]=" << gidx
                    << " out of bounds for groups.size()=" << node.groups.size() << " in "
                    << op_label;
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
            }
            if (!seen.insert(gidx).second) {
                std::ostringstream oss;
                oss << "duplicate index " << gidx << " in fd_stripped_group_indices in "
                    << op_label;
                ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
            }
        }
        if (seen.size() >= node.groups.size()) {
            std::ostringstream oss;
            oss << "fd_stripped_group_indices stripped all " << node.groups.size()
                << " group keys (must leave >= 1 unstripped key) in " << op_label;
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
        }
    }

    // 6. `phys_plan.fd_passthrough_agg_indices` bounds check (if populated).
    for (size_t i = 0u; i < node.phys_plan.fd_passthrough_agg_indices.size(); ++i) {
        const uint32_t aidx = node.phys_plan.fd_passthrough_agg_indices[i];
        if (static_cast<size_t>(aidx) >= node.expressions.size()) {
            std::ostringstream oss;
            oss << "fd_passthrough_agg_indices[" << i << "]=" << aidx
                << " out of bounds for expressions.size()=" << node.expressions.size() << " in "
                << op_label;
            ThrowPlanInvariantViolation("VerifyPhysicalPlanInvariants", rname, oss.str());
        }
    }
}

void MergeDisabledRulesCsv(PlanningTelemetry &telemetry,
                           const std::vector<std::string> &active_disabled) {
    std::vector<std::string> combined = active_disabled;
    if (!telemetry.disabled_rules.empty()) {
        std::vector<std::string> existing;
        ParseAndValidateDisabledRules(telemetry.disabled_rules, existing);
        combined.insert(combined.end(), existing.begin(), existing.end());
    }
    telemetry.disabled_rules = FormatCanonicalDisabledRules(combined);
}

} // namespace

void VerifyPhysicalPlanInvariants(const ExecNode &root, const char *rule_name) {
    const std::string rname =
        (rule_name != nullptr && rule_name[0] != '\0') ? std::string(rule_name) : std::string("unknown");
    VerifyNodeBottomUp(root, rname, 0);
}

void PhysicalPassManager::AddRule(unique_ptr<IPhysicalRule> rule) {
    if (rule) {
        rules_.push_back(std::move(rule));
    }
}

PhysicalPassManager PhysicalPassManager::CreateDefault() {
    PhysicalPassManager pm;
    pm.AddRule(MakeDagCteAndRollupShareRule());
    pm.AddRule(MakeFunctionalDependencyStripRule());
    pm.AddRule(MakeDictPropagationRule());
    pm.AddRule(MakeSubtreeMultiAggRecognizeRule());
    return pm;
}

bool PhysicalPassManager::Run(ExecNode &root,
                              PhysicalOptContext &ctx,
                              PlanningTelemetry *telemetry_out) const {
    const std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();

    std::vector<std::string> merged_disabled = ctx.disabled_rules;
    if (ctx.client_ctx != nullptr) {
        const std::vector<std::string> ctx_disabled = GetCanonicalDisabledRules(*ctx.client_ctx);
        merged_disabled.insert(merged_disabled.end(), ctx_disabled.begin(), ctx_disabled.end());
    }
    std::sort(merged_disabled.begin(), merged_disabled.end());
    merged_disabled.erase(std::unique(merged_disabled.begin(), merged_disabled.end()),
                          merged_disabled.end());
    ctx.disabled_rules = merged_disabled;

    const bool verify_invariants =
        ctx.verify_plan_invariants ||
        IsTruthyEnvString(std::getenv("TENZZA_VERIFY_PLAN_INVARIANTS")) ||
        (ctx.client_ctx != nullptr && IsVerifyPlanInvariantsEnabled(*ctx.client_ctx));

    if (telemetry_out != nullptr) {
        telemetry_out->execution_tier = ctx.execution_tier;
        MergeDisabledRulesCsv(*telemetry_out, merged_disabled);
    }

    bool any_changed = false;
    for (size_t i = 0u; i < rules_.size(); ++i) {
        IPhysicalRule *rule = rules_[i].get();
        if (rule == nullptr) {
            continue;
        }
        const char *rname = rule->Name();
        if (rname != nullptr && IsRuleDisabledInList(merged_disabled, rname)) {
            AppendUniqueName(ctx.skipped_disabled_rules, std::string(rname));
            continue;
        }
        if (rule->Apply(root, ctx)) {
            any_changed = true;
            if (rname != nullptr) {
                AppendUniqueName(ctx.fired_rules, std::string(rname));
                if (telemetry_out != nullptr) {
                    AppendUniqueName(telemetry_out->fired_rules, std::string(rname));
                }
            }
            if (verify_invariants) {
                VerifyPhysicalPlanInvariants(root, rname);
            }
        }
    }

    const std::chrono::steady_clock::time_point t_end = std::chrono::steady_clock::now();
    const int64_t raw_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count();
    const uint64_t elapsed_us = (raw_us > 0) ? static_cast<uint64_t>(raw_us) : 1ULL;
    ctx.planning_us += elapsed_us;
    if (telemetry_out != nullptr) {
        telemetry_out->planning_us += elapsed_us;
    }
    return any_changed;
}

} // namespace tenzza
} // namespace duckdb
