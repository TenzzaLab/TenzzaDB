// SPDX-License-Identifier: Apache-2.0
// Per-family DuckDB LogicalOperator -> `plan/exec_ir.hpp` ExecNode translators.
// Strict -std=c++11; ZERO includes of executor/ or optimizer/.

#include "planner/translators/operator_translators.hpp"

#include "duckdb/main/client_context.hpp"

#include <string>

namespace duckdb {
namespace tenzza {

namespace {

OperatorTranslationResult TranslateFamilyChecked(ClientContext &context,
                                                 const LogicalOperator &op,
                                                 OperatorTranslatorFamily expected_family,
                                                 const char *family_name) {
    OperatorTranslationResult res;
    res.family = ClassifyTranslatorFamily(op);
    if (res.family != expected_family) {
        res.ok = false;
        res.error = std::string("Operator does not belong to translator family ") + family_name;
        return res;
    }

    const GpuAdmissionDecision adm = EvaluateWholeQueryAdmission(op);
    if (!adm.admitted) {
        res.ok = false;
        res.error = adm.reason.empty() ? "Operator rejected by GPU admission" : adm.reason;
        return res;
    }

    std::string lower_err;
    res.node = LowerLogicalPlanToExecTree(context, op, lower_err);
    if (!res.node) {
        res.ok = false;
        res.error = lower_err.empty() ? "ExecNode lowering failed" : lower_err;
        return res;
    }

    res.ok = true;
    return res;
}

} // namespace

OperatorTranslatorFamily ClassifyTranslatorFamily(const LogicalOperator &op) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET:
    case LogicalOperatorType::LOGICAL_CHUNK_GET:
    case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
    case LogicalOperatorType::LOGICAL_EMPTY_RESULT:
    case LogicalOperatorType::LOGICAL_EXPRESSION_GET:
    case LogicalOperatorType::LOGICAL_DELIM_GET:
    case LogicalOperatorType::LOGICAL_CTE_REF:
        return OperatorTranslatorFamily::SCAN;

    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION:
        return OperatorTranslatorFamily::FILTER_PROJ;

    case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
    case LogicalOperatorType::LOGICAL_DISTINCT:
        return OperatorTranslatorFamily::AGG;

    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN:
        return OperatorTranslatorFamily::JOIN;

    case LogicalOperatorType::LOGICAL_WINDOW:
    case LogicalOperatorType::LOGICAL_ORDER_BY:
    case LogicalOperatorType::LOGICAL_TOP_N:
    case LogicalOperatorType::LOGICAL_LIMIT:
    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT:
    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
        return OperatorTranslatorFamily::WINDOW_SORT_LIMIT_SETOP_CTE;

    default:
        return OperatorTranslatorFamily::UNSUPPORTED;
    }
}

OperatorTranslationResult TranslateScanNode(ClientContext &context, const LogicalOperator &op) {
    return TranslateFamilyChecked(context, op, OperatorTranslatorFamily::SCAN, "SCAN");
}

OperatorTranslationResult TranslateFilterProjNode(ClientContext &context,
                                                  const LogicalOperator &op) {
    return TranslateFamilyChecked(context, op, OperatorTranslatorFamily::FILTER_PROJ,
                                  "FILTER_PROJ");
}

OperatorTranslationResult TranslateAggNode(ClientContext &context, const LogicalOperator &op) {
    return TranslateFamilyChecked(context, op, OperatorTranslatorFamily::AGG, "AGG");
}

OperatorTranslationResult TranslateJoinNode(ClientContext &context, const LogicalOperator &op) {
    return TranslateFamilyChecked(context, op, OperatorTranslatorFamily::JOIN, "JOIN");
}

OperatorTranslationResult TranslateWindowSortLimitSetOpCteNode(ClientContext &context,
                                                               const LogicalOperator &op) {
    return TranslateFamilyChecked(context, op,
                                  OperatorTranslatorFamily::WINDOW_SORT_LIMIT_SETOP_CTE,
                                  "WINDOW_SORT_LIMIT_SETOP_CTE");
}

shared_ptr<ExecNode> TranslateLogicalTreeToExecTree(ClientContext &context,
                                                    const LogicalOperator &root,
                                                    std::string &fail_reason) {
    fail_reason.clear();
    const GpuAdmissionDecision adm = EvaluateWholeQueryAdmission(root);
    if (!adm.admitted) {
        fail_reason = adm.reason.empty() ? "Query rejected by GPU admission" : adm.reason;
        return nullptr;
    }

    const OperatorTranslatorFamily fam = ClassifyTranslatorFamily(root);
    if (fam == OperatorTranslatorFamily::UNSUPPORTED) {
        fail_reason = "Unsupported root logical operator family";
        return nullptr;
    }

    return LowerLogicalPlanToExecTree(context, root, fail_reason);
}

} // namespace tenzza
} // namespace duckdb
