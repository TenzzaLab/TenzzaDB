// SPDX-License-Identifier: Apache-2.0
// Pure IR representation for pre-compiled PhysicalExprPlan execution trees
// (deterministic switch-based expression dispatch).
// Strict -std=c++11 compliant; ZERO includes of planner/, optimizer/, or executor/.
#pragma once

#include "duckdb/common/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class Expression;

namespace tenzza {

// Concrete execution family stamped once by planner/ for every expression node.
// Executor dispatches strictly via exhaustive switch (node.kind) with zero Try* probing.
enum class ExprOpDispatchKind : uint8_t {
    Unset = 0,
    ColumnRef = 1,
    Constant = 2,
    Cast = 3,
    TryCast = 4,
    SqlTryOperator = 5,
    Conjunction = 6,
    Comparison = 7,
    Between = 8,
    InList = 9,
    CaseWhen = 10,
    Coalesce = 11,
    NullIf = 12,
    GreatestLeast = 13,
    VmProgram = 14,
    DynamicString = 15,
    UnicodeCase = 16,
    RegexNfa = 17,
    RegexUnicode = 18,
    RegexReplace = 19,
    StringSimilarity = 20,
    StripAccents = 21,
    PrintfFormat = 22,
    TemporalExt = 23,
    NestedListStructMap = 24,
    M6Longtail = 25,
    AllowedMaskedHost = 26,
};

inline const char *ToString(ExprOpDispatchKind kind) {
    switch (kind) {
    case ExprOpDispatchKind::Unset:
        return "Unset";
    case ExprOpDispatchKind::ColumnRef:
        return "ColumnRef";
    case ExprOpDispatchKind::Constant:
        return "Constant";
    case ExprOpDispatchKind::Cast:
        return "Cast";
    case ExprOpDispatchKind::TryCast:
        return "TryCast";
    case ExprOpDispatchKind::SqlTryOperator:
        return "SqlTryOperator";
    case ExprOpDispatchKind::Conjunction:
        return "Conjunction";
    case ExprOpDispatchKind::Comparison:
        return "Comparison";
    case ExprOpDispatchKind::Between:
        return "Between";
    case ExprOpDispatchKind::InList:
        return "InList";
    case ExprOpDispatchKind::CaseWhen:
        return "CaseWhen";
    case ExprOpDispatchKind::Coalesce:
        return "Coalesce";
    case ExprOpDispatchKind::NullIf:
        return "NullIf";
    case ExprOpDispatchKind::GreatestLeast:
        return "GreatestLeast";
    case ExprOpDispatchKind::VmProgram:
        return "VmProgram";
    case ExprOpDispatchKind::DynamicString:
        return "DynamicString";
    case ExprOpDispatchKind::UnicodeCase:
        return "UnicodeCase";
    case ExprOpDispatchKind::RegexNfa:
        return "RegexNfa";
    case ExprOpDispatchKind::RegexUnicode:
        return "RegexUnicode";
    case ExprOpDispatchKind::RegexReplace:
        return "RegexReplace";
    case ExprOpDispatchKind::StringSimilarity:
        return "StringSimilarity";
    case ExprOpDispatchKind::StripAccents:
        return "StripAccents";
    case ExprOpDispatchKind::PrintfFormat:
        return "PrintfFormat";
    case ExprOpDispatchKind::TemporalExt:
        return "TemporalExt";
    case ExprOpDispatchKind::NestedListStructMap:
        return "NestedListStructMap";
    case ExprOpDispatchKind::M6Longtail:
        return "M6Longtail";
    case ExprOpDispatchKind::AllowedMaskedHost:
        return "AllowedMaskedHost";
    }
    return "Unset";
}

inline const char *ExprOpDispatchKindToName(ExprOpDispatchKind kind) {
    return ToString(kind);
}

// Single pre-lowered expression node with deterministic dispatch kind and metadata.
struct CompiledExprNode {
    ExprOpDispatchKind kind;
    uint32_t spec_id;
    int32_t const_arg_idx;
    uint32_t flags;
    std::string canonical_name;
    LogicalType return_type;
    const Expression *source_expr;
    std::vector<std::shared_ptr<CompiledExprNode>> children;

    CompiledExprNode()
        : kind(ExprOpDispatchKind::Unset),
          spec_id(0u),
          const_arg_idx(-1),
          flags(0u),
          return_type(LogicalType::INVALID),
          source_expr(nullptr) {}
};

// Operator-attached pre-compiled expression plan covering all root expressions of an ExecNode.
struct PhysicalExprPlan {
    std::vector<std::shared_ptr<CompiledExprNode>> root_exprs;
    bool compiled;

    PhysicalExprPlan() : compiled(false) {}

    bool Empty() const { return root_exprs.empty(); }
};

} // namespace tenzza
} // namespace duckdb
