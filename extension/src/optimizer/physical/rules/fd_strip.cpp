// SPDX-License-Identifier: Apache-2.0
// Post-GPU Physical Rule 2: `FunctionalDependencyStrip`
// Identifies provably sound functionally dependent GROUP BY keys — strictly
// deterministic derivations f(k) (or duplicate bare keys) over discrete or
// binary-collated base group keys — and marks redundant group key indices in
// `phys_plan.fd_stripped_group_indices` without mutating `output_bindings` or
// `output_types`. Never relies on approximate HLL NDV or nullable heuristics.
// Strict -std=c++11; ZERO executor/ includes; SC-08 CanonicalFuncName compliant.

#include "optimizer/physical/physical_pass_manager.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxFdWalkDepth = 128;

uint64_t PackBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

// Matches planner/fd_strip_and_rewriters.cpp:215-231 strictly:
// Exclude FLOAT/DOUBLE (-0.0/+0.0 group together yet diverge under CAST or 1/x)
// and non-binary VARCHAR collations (equal group keys can have distinct byte spellings).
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
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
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

bool CollectDeterministicColRefs(const Expression &expr,
                                 std::unordered_set<uint64_t> &refs_out,
                                 int depth) {
    if (depth > 64) {
        return false;
    }
    if (expr.IsVolatile()) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_PARAMETER ||
        cls == ExpressionClass::BOUND_DEFAULT ||
        cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF) {
        return false;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ref = expr.Cast<BoundColumnRefExpression>();
        if (ref.depth != 0) {
            return false;
        }
        refs_out.insert(PackBindingKey(ref.binding));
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
            if (!CollectDeterministicColRefs(*child, refs_out, depth + 1)) {
                ok = false;
            }
        });
    return ok;
}

bool ApplyFdStripToAggregate(ExecNode &agg) {
    agg.phys_plan.fd_stripped_group_indices.clear();
    if (agg.kind != ExecNodeKind::AGGREGATE || agg.groups.size() < 2u ||
        agg.has_grouping_sets || agg.children.empty() || !agg.children[0]) {
        return false;
    }
    const size_t num_groups = agg.groups.size();
    std::vector<uint8_t> stripped(num_groups, 0u);

    // Collect sound discrete / binary-collated bare column-ref group keys as
    // determinant base keys; strip exact duplicates on valid base types.
    std::unordered_map<uint64_t, size_t> kept_col_ref_owner;
    for (size_t g = 0u; g < num_groups; ++g) {
        if (!agg.groups[g] ||
            agg.groups[g]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        const BoundColumnRefExpression &ref = agg.groups[g]->Cast<BoundColumnRefExpression>();
        if (ref.depth != 0 || !IsValidFdBaseType(ref.return_type)) {
            continue;
        }
        const uint64_t bkey = PackBindingKey(ref.binding);
        if (kept_col_ref_owner.find(bkey) == kept_col_ref_owner.end()) {
            kept_col_ref_owner[bkey] = g;
        } else {
            stripped[g] = 1u;
        }
    }

    if (kept_col_ref_owner.empty()) {
        return false;
    }

    // Strip deterministic derivations f(k1, ..., km) whose referenced bindings are a
    // non-empty subset of kept discrete/binary-collated bare column-ref group keys.
    for (size_t g = 0u; g < num_groups; ++g) {
        if (stripped[g] != 0u || !agg.groups[g]) {
            continue;
        }
        if (agg.groups[g]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            continue;
        }
        std::unordered_set<uint64_t> refs;
        if (!CollectDeterministicColRefs(*agg.groups[g], refs, 0) || refs.empty()) {
            continue;
        }
        bool all_covered = true;
        for (std::unordered_set<uint64_t>::const_iterator it = refs.begin();
             it != refs.end(); ++it) {
            if (kept_col_ref_owner.find(*it) == kept_col_ref_owner.end()) {
                all_covered = false;
                break;
            }
        }
        if (all_covered) {
            stripped[g] = 1u;
        }
    }

    // Guarantee strictly >= 1 unstripped key remains.
    std::vector<uint32_t> stripped_indices;
    size_t unstripped_count = 0u;
    for (size_t g = 0u; g < num_groups; ++g) {
        if (stripped[g] != 0u) {
            stripped_indices.push_back(static_cast<uint32_t>(g));
        } else {
            ++unstripped_count;
        }
    }
    if (stripped_indices.empty() || unstripped_count == 0u) {
        return false;
    }

    agg.phys_plan.fd_stripped_group_indices.swap(stripped_indices);
    return true;
}

bool ApplyFdStripRecursive(ExecNode &node, int depth) {
    if (depth > kMaxFdWalkDepth) {
        return false;
    }
    bool changed = false;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c] && ApplyFdStripRecursive(*node.children[c], depth + 1)) {
            changed = true;
        }
    }
    if (node.kind == ExecNodeKind::AGGREGATE && ApplyFdStripToAggregate(node)) {
        changed = true;
    }
    return changed;
}

class FunctionalDependencyStripRule : public IPhysicalRule {
public:
    const char *Name() const override {
        return "FunctionalDependencyStrip";
    }

    bool Apply(ExecNode &root, PhysicalOptContext & /*ctx*/) override {
        return ApplyFdStripRecursive(root, 0);
    }
};

} // namespace

unique_ptr<IPhysicalRule> MakeFunctionalDependencyStripRule() {
    return unique_ptr<IPhysicalRule>(new FunctionalDependencyStripRule());
}

} // namespace tenzza
} // namespace duckdb
