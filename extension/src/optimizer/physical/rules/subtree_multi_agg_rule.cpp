// SPDX-License-Identifier: Apache-2.0
// Post-GPU Physical Rule 4: `SubtreeMultiAggRecognize`
// Recognizes eligible fixed-width leaf AGGREGATE / TOP_N -> AGGREGATE subtrees
// over SEQ_SCAN using `plan/gpu_capability_contract.hpp` (ZERO executor/ includes).
// Suppressed under Tier1Base.
// Strict -std=c++11; SC-08 CanonicalFuncName compliant.

#include "optimizer/physical/physical_pass_manager.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "plan/exec_ir.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxSubtreeWalkDepth = 128;

uint64_t SubtreeMinRowsThreshold() {
    const char *env = std::getenv("TENZZA_GPU_SUBTREE_MIN_ROWS");
    if (env == nullptr || env[0] == '\0') {
        return 100000ULL;
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return 100000ULL;
    }
    return static_cast<uint64_t>(parsed);
}

bool IsSupportedFixedWidthType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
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
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
        return true;
    case LogicalTypeId::DECIMAL:
        return DecimalType::GetWidth(type) <= 18u;
    default:
        return false;
    }
}

bool IsExprFixedWidthAndGpuCapable(const Expression &expr, int depth) {
    if (depth > 32) {
        return false;
    }
    if (!IsSupportedFixedWidthType(expr.return_type)) {
        return false;
    }
    std::string reason;
    plan::ExprCapabilityOptions opts;
    if (plan::ClassifyExprGpuCapability(expr, &reason, opts) !=
        plan::ExprGpuCapability::NATIVE_GPU) {
        return false;
    }
    bool all_children_fixed = true;
    ExpressionIterator::EnumerateChildren(
        const_cast<Expression &>(expr), [&](unique_ptr<Expression> &child) {
            if (!all_children_fixed || !child) {
                all_children_fixed = false;
                return;
            }
            if (!IsExprFixedWidthAndGpuCapable(*child, depth + 1)) {
                all_children_fixed = false;
            }
        });
    return all_children_fixed;
}

bool IsSupportedSubtreeAggOp(const BoundAggregateExpression &ba) {
    if (ba.IsDistinct() || ba.filter != nullptr || ba.order_bys != nullptr) {
        return false;
    }
    const std::string cname = CanonicalFuncName(ba);
    if (cname == "count_star" || (cname == "count" && ba.children.empty())) {
        return true;
    }
    if (ba.children.size() != 1u || !ba.children[0]) {
        return false;
    }
    if (!(cname == "count" || cname == "sum" || cname == "sum_no_overflow" ||
          cname == "min" || cname == "max" || cname == "avg")) {
        return false;
    }
    // DuckDB SUM(BIGINT) returns HUGEINT, which is handled by 128-bit accumulator.
    const LogicalTypeId ret_id = ba.return_type.id();
    const bool ret_ok = IsSupportedFixedWidthType(ba.return_type) ||
                        ret_id == LogicalTypeId::HUGEINT ||
                        ret_id == LogicalTypeId::UHUGEINT;
    if (!ret_ok) {
        return false;
    }
    return IsExprFixedWidthAndGpuCapable(*ba.children[0], 0);
}

// Walks optional FILTER / PROJECTION chain down to leaf SEQ_SCAN, ensuring all
// expressions are fixed-width GPU-capable and leaf meets minimum row threshold.
const ExecNode *FindEligibleFixedLeafScan(const ExecNode &node,
                                          uint64_t min_rows,
                                          int chain_depth) {
    if (chain_depth > 8) {
        return nullptr;
    }
    if (node.kind == ExecNodeKind::SEQ_SCAN) {
        uint64_t rows = 0ULL;
        if (node.est_stats.populated) {
            rows = node.est_stats.est_rows;
        } else if (node.has_estimated_cardinality) {
            rows = node.estimated_cardinality;
        }
        if (rows < min_rows) {
            return nullptr;
        }
        return &node;
    }
    if (node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION) {
        if (node.children.size() != 1u || !node.children[0]) {
            return nullptr;
        }
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i] ||
                !IsExprFixedWidthAndGpuCapable(*node.expressions[i], 0)) {
                return nullptr;
            }
        }
        return FindEligibleFixedLeafScan(*node.children[0], min_rows, chain_depth + 1);
    }
    return nullptr;
}

bool IsEligibleLeafAggregate(const ExecNode &agg, uint64_t min_rows) {
    if (agg.kind != ExecNodeKind::AGGREGATE || agg.children.size() != 1u || !agg.children[0]) {
        return false;
    }
    if (agg.has_grouping_sets || agg.has_agg_filters || agg.has_extended_aggs ||
        agg.is_two_stage_gpu_agg) {
        return false;
    }
    if (agg.groups.empty() || agg.groups.size() > 8u) {
        return false;
    }
    if (agg.expressions.empty() || agg.expressions.size() > 16u) {
        return false;
    }
    for (size_t g = 0u; g < agg.groups.size(); ++g) {
        if (!agg.groups[g] || !IsExprFixedWidthAndGpuCapable(*agg.groups[g], 0)) {
            return false;
        }
    }
    for (size_t a = 0u; a < agg.expressions.size(); ++a) {
        if (!agg.expressions[a] ||
            agg.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        if (!IsSupportedSubtreeAggOp(agg.expressions[a]->Cast<BoundAggregateExpression>())) {
            return false;
        }
    }
    return FindEligibleFixedLeafScan(*agg.children[0], min_rows, 0) != nullptr;
}

void ClearSubtreeMatchRecursive(ExecNode &node, int depth) {
    if (depth > kMaxSubtreeWalkDepth) {
        return;
    }
    node.phys_plan.subtree_multi_agg_matched = false;
    if (node.phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            ClearSubtreeMatchRecursive(*node.children[c], depth + 1);
        }
    }
}

bool MatchSubtreeRecursive(ExecNode &node, uint64_t min_rows, int depth) {
    if (depth > kMaxSubtreeWalkDepth) {
        return false;
    }
    node.phys_plan.subtree_multi_agg_matched = false;
    if (node.phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
    }

    // Pattern B: TOP_N -> AGGREGATE -> [FILTER/PROJECTION]* -> SEQ_SCAN
    if (node.kind == ExecNodeKind::TOP_N && node.has_limit && node.limit_val > 0 &&
        node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == ExecNodeKind::AGGREGATE &&
        IsEligibleLeafAggregate(*node.children[0], min_rows)) {
        ExecNode &agg = *node.children[0];
        bool orders_ok = !node.orders.empty();
        for (size_t o = 0u; orders_ok && o < node.orders.size(); ++o) {
            if (!node.orders[o].expression ||
                !IsExprFixedWidthAndGpuCapable(*node.orders[o].expression, 0)) {
                orders_ok = false;
            }
        }
        if (orders_ok) {
            ClearSubtreeMatchRecursive(agg, depth + 1);
            node.phys_plan.subtree_multi_agg_matched = true;
            agg.phys_plan.subtree_multi_agg_matched = true;
            agg.phys_plan.agg_strategy = AggStrategy::SubtreeMultiAgg;
            return true;
        }
    }

    // Pattern A: AGGREGATE -> [FILTER/PROJECTION]* -> SEQ_SCAN
    if (node.kind == ExecNodeKind::AGGREGATE && IsEligibleLeafAggregate(node, min_rows)) {
        ClearSubtreeMatchRecursive(node, depth);
        node.phys_plan.subtree_multi_agg_matched = true;
        node.phys_plan.agg_strategy = AggStrategy::SubtreeMultiAgg;
        return true;
    }

    bool matched = false;
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c] && MatchSubtreeRecursive(*node.children[c], min_rows, depth + 1)) {
            matched = true;
        }
    }
    return matched;
}

class SubtreeMultiAggRecognizeRule : public IPhysicalRule {
public:
    const char *Name() const override {
        return "SubtreeMultiAggRecognize";
    }

    bool Apply(ExecNode &root, PhysicalOptContext &ctx) override {
        if (ctx.execution_tier == ExecutionTier::Tier1Base) {
            ClearSubtreeMatchRecursive(root, 0);
            return false;
        }
        const uint64_t min_rows = SubtreeMinRowsThreshold();
        return MatchSubtreeRecursive(root, min_rows, 0);
    }
};

} // namespace

unique_ptr<IPhysicalRule> MakeSubtreeMultiAggRecognizeRule() {
    return unique_ptr<IPhysicalRule>(new SubtreeMultiAggRecognizeRule());
}

} // namespace tenzza
} // namespace duckdb
