// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Interval operand planning changes are licensed under LicenseRef-MITNAR-1.0.
// Original code: Apache-2.0. Format plan and integer conversion changes: MITNAR-1.0, TenzzaLab 2026.
// Pure IR representation for pre-compiled PhysicalExprPlan execution trees
// (deterministic switch-based expression dispatch).
// Strict -std=c++11 compliant; ZERO includes of planner/, optimizer/, or executor/.
#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "../../../engine/common/text_and_format/printf_spec.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class Expression;

namespace tenzza {

struct LoweredExprProgram;
struct CompiledExprNode;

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

// A constant format is split during lowering. Argument indices refer to the
// original children so repeated fields share their source column.
struct CompiledFormatPlan {
    struct Piece {
        std::string literal;
        size_t arg_idx = 0u; // child zero is the pattern; zero denotes a literal
        bool has_spec = false;
        bool reinterpret_signed = false;
        ::tenzza::common::text::printf_cast::FmtSpecDesc spec{};
    };
    std::vector<Piece> pieces;
    std::vector<bool> arg_used;
    bool always_null = false;
};

// SQL TRY may need either the parsed value or a three-valued NULL test.
enum class IntervalParseOp : uint8_t { None, Value, IsNull, IsNotNull };

// Explicit execution mode stamped once by planner/ for SQL TRY(...) (`OPERATOR_TRY`).
enum class SqlTryExecMode : uint8_t {
    Unset = 0,
    IntervalParse = 1,
    CheckedCast = 2,
    MaskedHostSlab = 3,
    VmNullOnError = 4,
    TemporalNullOnError = 5,
    Evaluate = 6,
    CheckedText = 7,
};

inline const char *ToString(SqlTryExecMode mode) {
    switch (mode) {
    case SqlTryExecMode::Unset:
        return "Unset";
    case SqlTryExecMode::IntervalParse:
        return "IntervalParse";
    case SqlTryExecMode::CheckedCast:
        return "CheckedCast";
    case SqlTryExecMode::MaskedHostSlab:
        return "MaskedHostSlab";
    case SqlTryExecMode::VmNullOnError:
        return "VmNullOnError";
    case SqlTryExecMode::TemporalNullOnError:
        return "TemporalNullOnError";
    case SqlTryExecMode::Evaluate:
        return "Evaluate";
    case SqlTryExecMode::CheckedText:
        return "CheckedText";
    }
    return "Unset";
}

// Planner-stamped deterministic native GPU parser kind for checked VARCHAR casts
// extracted under SQL TRY(...) (zero runtime probing in executor/).
enum class CheckedTextCastKind : uint8_t {
    None = 0,
    StrictVarcharTryCast = 1,
    StrictVarcharExtCast = 2,
    StrictIntervalText = 3,
    TryIntervalText = 4,
    TryVarcharTryCast = 5,
    TryVarcharExtCast = 6,
};

inline const char *ToString(CheckedTextCastKind kind) {
    switch (kind) {
    case CheckedTextCastKind::None:
        return "None";
    case CheckedTextCastKind::StrictVarcharTryCast:
        return "StrictVarcharTryCast";
    case CheckedTextCastKind::StrictVarcharExtCast:
        return "StrictVarcharExtCast";
    case CheckedTextCastKind::StrictIntervalText:
        return "StrictIntervalText";
    case CheckedTextCastKind::TryIntervalText:
        return "TryIntervalText";
    case CheckedTextCastKind::TryVarcharTryCast:
        return "TryVarcharTryCast";
    case CheckedTextCastKind::TryVarcharExtCast:
        return "TryVarcharExtCast";
    }
    return "None";
}

// Per-slot active-row guard predicate for lazy SQL branches (CASE, COALESCE,
// short-circuiting WHEN conjunctions).
enum class CheckedTextGuardKind : uint8_t {
    IsTrue = 0,
    IsNotTrue = 1,
    IsNull = 2,
};

struct CheckedTextGuardTerm {
    CheckedTextGuardKind kind;
    bool needs_active_rows;
    std::shared_ptr<const Expression> expr;
    std::shared_ptr<CompiledExprNode> compiled_expr;
    std::shared_ptr<const LoweredExprProgram> vm_null_on_error_prog;

    CheckedTextGuardTerm()
        : kind(CheckedTextGuardKind::IsTrue), needs_active_rows(false) {}
};

// Pre-compiled strict/throwing text conversion extracted under SQL TRY(...).
// Evaluated once into synthetic column `binding`, explicitly separating genuine
// source NULLs from conversion errors before invoking NULL-consuming parents.
struct CheckedTextCastSlot {
    CheckedTextCastKind cast_kind;
    ColumnBinding binding;
    LogicalType target_type;
    bool source_needs_active_rows;
    std::shared_ptr<const Expression> source_expr;
    std::shared_ptr<CompiledExprNode> compiled_source;
    std::vector<CheckedTextGuardTerm> guards;

    CheckedTextCastSlot()
        : cast_kind(CheckedTextCastKind::None),
          binding(0, 0),
          target_type(LogicalType::INVALID),
          source_needs_active_rows(false) {}
};

// Explicit same-plan error subdivision strategy stamped once by planner/ for
// catchable SQL execution errors in `SqlTryExecMode::Evaluate` / `TemporalNullOnError`.
enum class SqlTryErrorIsolationMode : uint8_t {
    None = 0,
    ConstantNullOnError = 1,
    BinarySplit = 2,
};

inline const char *ToString(SqlTryErrorIsolationMode mode) {
    switch (mode) {
    case SqlTryErrorIsolationMode::None:
        return "None";
    case SqlTryErrorIsolationMode::ConstantNullOnError:
        return "ConstantNullOnError";
    case SqlTryErrorIsolationMode::BinarySplit:
        return "BinarySplit";
    }
    return "None";
}

// Planner-bound deterministic handler for `SqlTryExecMode::TemporalNullOnError`
// (zero runtime probing between pre-key dynamic scalar specs and extended temporal ops).
enum class SqlTryTemporalHandler : uint8_t {
    None = 0,
    DynScalarSpec = 1,
    TemporalExt = 2,
};

inline const char *ToString(SqlTryTemporalHandler handler) {
    switch (handler) {
    case SqlTryTemporalHandler::None:
        return "None";
    case SqlTryTemporalHandler::DynScalarSpec:
        return "DynScalarSpec";
    case SqlTryTemporalHandler::TemporalExt:
        return "TemporalExt";
    }
    return "None";
}

// Pre-bound input column reference for row compaction and authorized host bridging.
struct SqlTryInputBinding {
    ColumnBinding binding;
    idx_t ref_index;
    bool is_bound_ref;
    LogicalType logical_type;

    SqlTryInputBinding()
        : binding(0, 0),
          ref_index(0),
          is_bound_ref(false),
          logical_type(LogicalType::INVALID) {}
};

// Complete planner-owned execution plan for a SQL `OPERATOR_TRY` node.
struct CompiledSqlTryPlan {
    SqlTryExecMode exec_mode;
    SqlTryErrorIsolationMode error_isolation_mode;
    SqlTryTemporalHandler temporal_handler;
    IntervalParseOp interval_parse;
    uint64_t checked_cast_spec;
    bool allow_masked_host;
    bool is_volatile;
    std::shared_ptr<const Expression> primary_expr;
    const Expression *bound_primary_expr;
    std::shared_ptr<const LoweredExprProgram> vm_null_on_error_prog;
    std::vector<SqlTryInputBinding> inputs;
    std::shared_ptr<const Expression> host_op_expr;
    std::vector<CheckedTextCastSlot> checked_text_casts;
    std::shared_ptr<const CompiledSqlTryPlan> body_try_plan;

    CompiledSqlTryPlan()
        : exec_mode(SqlTryExecMode::Unset),
          error_isolation_mode(SqlTryErrorIsolationMode::None),
          temporal_handler(SqlTryTemporalHandler::None),
          interval_parse(IntervalParseOp::None),
          checked_cast_spec(0u),
          allow_masked_host(false),
          is_volatile(false),
          bound_primary_expr(nullptr) {}
};

// Single pre-lowered expression node with deterministic dispatch kind and metadata.
struct CompiledExprNode {
    ExprOpDispatchKind kind;
    uint32_t spec_id;
    int32_t const_arg_idx;
    uint32_t flags;
    bool regex_byte_program = false;
    // A fused temporal operator reads the count from its interval child's
    // sole compiled input. Zero denotes a fully evaluated interval column.
    uint8_t interval_unit = 0u;
    std::string canonical_name;
    LogicalType return_type;
    const Expression *source_expr;
    std::shared_ptr<const CompiledFormatPlan> format_plan;
    std::shared_ptr<const CompiledSqlTryPlan> sql_try_plan;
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
