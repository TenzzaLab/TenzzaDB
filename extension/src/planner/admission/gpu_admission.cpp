// SPDX-License-Identifier: Apache-2.0
// Pure GPU admission boundary implementation backed strictly by
// `plan/gpu_capability_contract.hpp`, `plan/memory_bounded_policy.hpp`, and
// `common/duckdb_type_bridge.hpp`.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.

#include "planner/admission/gpu_admission.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_window.hpp"

#include <string>

namespace duckdb {
namespace tenzza {

namespace {

static const int kMaxAdmissionDepth = 128;

bool IsSupportedLogicalOperatorType(LogicalOperatorType op_type) {
    switch (op_type) {
    case LogicalOperatorType::LOGICAL_GET:
    case LogicalOperatorType::LOGICAL_CHUNK_GET:
    case LogicalOperatorType::LOGICAL_DELIM_GET:
    case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
    case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
    case LogicalOperatorType::LOGICAL_EMPTY_RESULT:
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN:
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
    case LogicalOperatorType::LOGICAL_DISTINCT:
    case LogicalOperatorType::LOGICAL_WINDOW:
    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT:
    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
    case LogicalOperatorType::LOGICAL_CTE_REF:
        return true;
    default:
        return false;
    }
}

bool IsMixedModeUnaryOrLeafType(LogicalOperatorType op_type) {
    switch (op_type) {
    case LogicalOperatorType::LOGICAL_GET:
    case LogicalOperatorType::LOGICAL_CHUNK_GET:
    case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
    case LogicalOperatorType::LOGICAL_EMPTY_RESULT:
    case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION:
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
    case LogicalOperatorType::LOGICAL_DISTINCT:
        return true;
    default:
        return false;
    }
}

bool HasVarcharTypeRecursive(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::BLOB:
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return HasVarcharTypeRecursive(ListType::GetChildType(type));
    case LogicalTypeId::ARRAY:
        return HasVarcharTypeRecursive(ArrayType::GetChildType(type));
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(type);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (HasVarcharTypeRecursive(fields[i].second)) {
                return true;
            }
        }
        return false;
    }
    default:
        return false;
    }
}

bool CheckTypeListCollations(const vector<LogicalType> &types_list,
                             const char *site_label,
                             bool &has_varchar_out,
                             GpuAdmissionDecision &dec) {
    for (size_t i = 0u; i < types_list.size(); ++i) {
        std::string bad_coll;
        if (!ValidateBinaryVarcharTypeRecursive(types_list[i], bad_coll)) {
            dec.admitted = false;
            dec.capability = plan::ExprGpuCapability::UNSUPPORTED;
            dec.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            dec.has_non_binary_collation = true;
            dec.non_binary_collation = bad_coll;
            dec.reason = std::string("Non-binary VARCHAR ") + site_label + " collation '" +
                         bad_coll + "' rejected fail-closed";
            return false;
        }
        if (HasVarcharTypeRecursive(types_list[i])) {
            has_varchar_out = true;
        }
    }
    return true;
}

bool CheckExprCollationsRecursive(const Expression &expr, std::string &collation_out) {
    if (!ValidateBinaryVarcharTypeRecursive(expr.return_type, collation_out)) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!ok) {
            return;
        }
        if (!CheckExprCollationsRecursive(child, collation_out)) {
            ok = false;
        }
    });
    return ok;
}

void CombineDecisionInto(GpuAdmissionDecision &dst, const GpuAdmissionDecision &src) {
    dst.inspected_operators += src.inspected_operators;
    dst.inspected_expressions += src.inspected_expressions;
    dst.requires_morsel_chunking = dst.requires_morsel_chunking || src.requires_morsel_chunking;
    if (src.has_non_binary_collation && !dst.has_non_binary_collation) {
        dst.has_non_binary_collation = true;
        dst.non_binary_collation = src.non_binary_collation;
    }
    if (!src.admitted) {
        if (dst.admitted || dst.reason.empty()) {
            dst.support_code = src.support_code;
            dst.reason = src.reason;
        }
        dst.admitted = false;
        dst.capability = plan::ExprGpuCapability::UNSUPPORTED;
        return;
    }
    dst.capability = plan::detail::CombineCapability(dst.capability, src.capability);
}

bool InspectExpressionInto(const Expression &expr,
                           const GpuAdmissionOptions &opts,
                           GpuAdmissionDecision &acc) {
    const GpuAdmissionDecision ed = EvaluateExpressionAdmission(expr, opts);
    CombineDecisionInto(acc, ed);
    return acc.admitted;
}

void EvaluateTreePostOrder(const LogicalOperator &op,
                           const GpuAdmissionOptions &opts,
                           bool mixed_mode_strict_unary,
                           int depth,
                           GpuAdmissionDecision &acc) {
    if (depth > kMaxAdmissionDepth) {
        acc.admitted = false;
        acc.capability = plan::ExprGpuCapability::UNSUPPORTED;
        acc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
        acc.reason = "Logical plan exceeds maximum GPU admission recursion depth";
        return;
    }

    for (size_t i = 0u; i < op.children.size(); ++i) {
        if (!op.children[i]) {
            acc.admitted = false;
            acc.capability = plan::ExprGpuCapability::UNSUPPORTED;
            acc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
            acc.reason = "Null child operator in logical plan";
            return;
        }
        EvaluateTreePostOrder(*op.children[i], opts, mixed_mode_strict_unary, depth + 1, acc);
        if (!acc.admitted) {
            return;
        }
    }

    const GpuAdmissionDecision op_dec = EvaluateOperatorAdmission(op, opts);
    CombineDecisionInto(acc, op_dec);
    if (!acc.admitted) {
        return;
    }

    if (mixed_mode_strict_unary) {
        if (!IsMixedModeUnaryOrLeafType(op.type) || op.children.size() > 1u) {
            acc.is_pure_leaf_or_unary_subtree = false;
            acc.admitted = false;
            acc.capability = plan::ExprGpuCapability::UNSUPPORTED;
            acc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
            acc.reason = "Operator is not eligible for mixed-mode unary/leaf GPU subtree pushdown";
            return;
        }
    } else if (!IsMixedModeUnaryOrLeafType(op.type) || op.children.size() > 1u) {
        acc.is_pure_leaf_or_unary_subtree = false;
    }
}

} // namespace

bool ValidateBinaryVarcharTypeRecursive(const LogicalType &type, std::string &collation_out) {
    switch (type.id()) {
    case LogicalTypeId::VARCHAR:
        if (!IsBinaryVarcharType(type)) {
            collation_out = StringType::GetCollation(type);
            return false;
        }
        return true;
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
        return ValidateBinaryVarcharTypeRecursive(ListType::GetChildType(type), collation_out);
    case LogicalTypeId::ARRAY:
        return ValidateBinaryVarcharTypeRecursive(ArrayType::GetChildType(type), collation_out);
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(type);
        for (size_t i = 0u; i < fields.size(); ++i) {
            if (!ValidateBinaryVarcharTypeRecursive(fields[i].second, collation_out)) {
                return false;
            }
        }
        return true;
    }
    default:
        return true;
    }
}

GpuAdmissionDecision EvaluateExpressionAdmission(const Expression &expr,
                                                 const GpuAdmissionOptions &opts) {
    GpuAdmissionDecision dec;
    dec.inspected_expressions = 1u;

    std::string bad_collation;
    if (!CheckExprCollationsRecursive(expr, bad_collation)) {
        dec.admitted = false;
        dec.capability = plan::ExprGpuCapability::UNSUPPORTED;
        dec.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        dec.has_non_binary_collation = true;
        dec.non_binary_collation = bad_collation;
        dec.reason = "Non-binary VARCHAR collation '" + bad_collation +
                     "' rejected fail-closed by GPU admission";
        return dec;
    }

    plan::ExprCapabilityOptions cap_opts;
    cap_opts.reject_volatile = opts.reject_volatile;
    std::string cap_reason;
    const plan::ExprGpuCapability cap =
        plan::ClassifyExprGpuCapability(expr, &cap_reason, cap_opts);
    dec.capability = cap;

    if (cap == plan::ExprGpuCapability::UNSUPPORTED) {
        dec.admitted = false;
        dec.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        dec.reason = cap_reason.empty() ? "Expression unsupported on GPU" : cap_reason;
        return dec;
    }

    if (cap == plan::ExprGpuCapability::ALLOWED_MASKED_HOST && !opts.allow_masked_host_leaves) {
        dec.admitted = false;
        dec.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        dec.reason = "Masked-host expression leaf disallowed by caller admission options";
        return dec;
    }

    dec.admitted = true;
    dec.support_code = TenzzaSupportCode::SUPPORTED;
    return dec;
}

GpuAdmissionDecision EvaluateOperatorAdmission(const LogicalOperator &op,
                                               const GpuAdmissionOptions &opts) {
    GpuAdmissionDecision dec;
    dec.admitted = true;
    dec.capability = plan::ExprGpuCapability::NATIVE_GPU;
    dec.support_code = TenzzaSupportCode::SUPPORTED;
    dec.inspected_operators = 1u;
    dec.is_pure_leaf_or_unary_subtree =
        IsMixedModeUnaryOrLeafType(op.type) && op.children.size() <= 1u;

    if (!IsSupportedLogicalOperatorType(op.type)) {
        dec.admitted = false;
        dec.capability = plan::ExprGpuCapability::UNSUPPORTED;
        dec.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
        dec.reason = "Unsupported DuckDB logical operator type for GPU execution";
        return dec;
    }

    bool has_varchar_output = false;
    if (!CheckTypeListCollations(op.types, "output", has_varchar_output, dec)) {
        return dec;
    }

    if (op.type == LogicalOperatorType::LOGICAL_GET) {
        const LogicalGet &get = op.Cast<LogicalGet>();
        if (!CheckTypeListCollations(get.returned_types, "scan", has_varchar_output, dec)) {
            return dec;
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
        const LogicalCTERef &cref = op.Cast<LogicalCTERef>();
        if (cref.is_recurring) {
            dec.admitted = false;
            dec.capability = plan::ExprGpuCapability::UNSUPPORTED;
            dec.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
            dec.reason = "Recursive CTE (is_recurring=true) rejected fail-closed by GPU admission";
            return dec;
        }
        if (!CheckTypeListCollations(cref.chunk_types, "cte_ref", has_varchar_output, dec)) {
            return dec;
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        const LogicalDelimGet &dget = op.Cast<LogicalDelimGet>();
        if (!CheckTypeListCollations(dget.chunk_types, "delim_get", has_varchar_output, dec)) {
            return dec;
        }
    } else if (op.type == LogicalOperatorType::LOGICAL_CHUNK_GET) {
        const LogicalColumnDataGet &cget = op.Cast<LogicalColumnDataGet>();
        if (!CheckTypeListCollations(cget.chunk_types, "chunk_get", has_varchar_output, dec)) {
            return dec;
        }
        if (cget.collection &&
            !CheckTypeListCollations(cget.collection->Types(), "chunk_collection",
                                     has_varchar_output, dec)) {
            return dec;
        }
    }

    // Generic operator expressions (FILTER, PROJECTION, AGGREGATE aggregates, WINDOW, etc.)
    for (size_t i = 0u; i < op.expressions.size(); ++i) {
        if (op.expressions[i] && !InspectExpressionInto(*op.expressions[i], opts, dec)) {
            return dec;
        }
    }

    // Operator-specific expression lists
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        const LogicalAggregate &agg = op.Cast<LogicalAggregate>();
        for (size_t i = 0u; i < agg.groups.size(); ++i) {
            if (agg.groups[i] && !InspectExpressionInto(*agg.groups[i], opts, dec)) {
                return dec;
            }
        }
        if (has_varchar_output &&
            opts.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
            opts.live_headroom_bytes < plan::MemoryBoundedPolicy::kTightHeadroom6GiB) {
            dec.requires_morsel_chunking = true;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN: {
        // LogicalComparisonJoin serves COMPARISON_JOIN, DELIM_JOIN, and ASOF_JOIN.
        const LogicalComparisonJoin &join = static_cast<const LogicalComparisonJoin &>(op);
        for (size_t i = 0u; i < join.conditions.size(); ++i) {
            if (join.conditions[i].left &&
                !InspectExpressionInto(*join.conditions[i].left, opts, dec)) {
                return dec;
            }
            if (join.conditions[i].right &&
                !InspectExpressionInto(*join.conditions[i].right, opts, dec)) {
                return dec;
            }
        }
        if (join.predicate && !InspectExpressionInto(*join.predicate, opts, dec)) {
            return dec;
        }
        for (size_t i = 0u; i < join.duplicate_eliminated_columns.size(); ++i) {
            if (join.duplicate_eliminated_columns[i] &&
                !InspectExpressionInto(*join.duplicate_eliminated_columns[i], opts, dec)) {
                return dec;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ANY_JOIN: {
        const LogicalAnyJoin &ajoin = op.Cast<LogicalAnyJoin>();
        if (ajoin.condition && !InspectExpressionInto(*ajoin.condition, opts, dec)) {
            return dec;
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_ORDER_BY: {
        const LogicalOrder &ord = op.Cast<LogicalOrder>();
        for (size_t i = 0u; i < ord.orders.size(); ++i) {
            if (ord.orders[i].expression &&
                !InspectExpressionInto(*ord.orders[i].expression, opts, dec)) {
                return dec;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_TOP_N: {
        const LogicalTopN &topn = op.Cast<LogicalTopN>();
        for (size_t i = 0u; i < topn.orders.size(); ++i) {
            if (topn.orders[i].expression &&
                !InspectExpressionInto(*topn.orders[i].expression, opts, dec)) {
                return dec;
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_DISTINCT: {
        const LogicalDistinct &dist = op.Cast<LogicalDistinct>();
        for (size_t i = 0u; i < dist.distinct_targets.size(); ++i) {
            if (dist.distinct_targets[i] &&
                !InspectExpressionInto(*dist.distinct_targets[i], opts, dec)) {
                return dec;
            }
        }
        if (dist.order_by) {
            for (size_t i = 0u; i < dist.order_by->orders.size(); ++i) {
                if (dist.order_by->orders[i].expression &&
                    !InspectExpressionInto(*dist.order_by->orders[i].expression, opts, dec)) {
                    return dec;
                }
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_EXPRESSION_GET: {
        const LogicalExpressionGet &eget = op.Cast<LogicalExpressionGet>();
        for (size_t r = 0u; r < eget.expressions.size(); ++r) {
            for (size_t c = 0u; c < eget.expressions[r].size(); ++c) {
                if (eget.expressions[r][c] &&
                    !InspectExpressionInto(*eget.expressions[r][c], opts, dec)) {
                    return dec;
                }
            }
        }
        break;
    }
    case LogicalOperatorType::LOGICAL_WINDOW: {
        if (opts.live_headroom_bytes != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
            opts.live_headroom_bytes < plan::MemoryBoundedPolicy::kTightHeadroom6GiB) {
            dec.requires_morsel_chunking = true;
        }
        break;
    }
    default:
        break;
    }

    return dec;
}

GpuAdmissionDecision EvaluateWholeQueryAdmission(const LogicalOperator &root,
                                                 const GpuAdmissionOptions &opts) {
    GpuAdmissionDecision acc;
    acc.admitted = true;
    acc.capability = plan::ExprGpuCapability::NATIVE_GPU;
    acc.support_code = TenzzaSupportCode::SUPPORTED;
    acc.is_pure_leaf_or_unary_subtree = true;
    EvaluateTreePostOrder(root, opts, false, 0, acc);
    return acc;
}

GpuAdmissionDecision EvaluateMixedModeSubtreeAdmission(const LogicalOperator &subtree_root,
                                                       const GpuAdmissionOptions &opts) {
    GpuAdmissionDecision acc;
    acc.admitted = true;
    acc.capability = plan::ExprGpuCapability::NATIVE_GPU;
    acc.support_code = TenzzaSupportCode::SUPPORTED;
    acc.is_pure_leaf_or_unary_subtree = true;
    EvaluateTreePostOrder(subtree_root, opts, true, 0, acc);
    return acc;
}

} // namespace tenzza
} // namespace duckdb
