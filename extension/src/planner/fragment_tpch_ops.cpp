// SPDX-License-Identifier: Apache-2.0
// Lowering support for extended analytical relational operators (correlated/delim joins,
// materialized CTEs, comparison/arbitrary/cross joins, in-memory column data scans,
// window frame classification, and bag/distinct set operations). Strict -std=c++11.
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_framed_distinct.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_cte.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

enum class JoinKeyShape { EQUI_ONLY, EQUI_REQUIRED, ANY };

struct JoinVariantInfo {
    TenzzaJoinVariant variant;
    const char *id;
    const char *family;
    JoinKeyShape keys;
};

// Registration, force parsing, eligibility and runtime telemetry share the
// same identities. AUTO and unrecognized values do not name executed kernels.
constexpr JoinVariantInfo kJoinVariants[] = {
    {TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST, "join.j1_smem_broadcast", "hash_join_smem_broadcast", JoinKeyShape::EQUI_ONLY},
    {TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE, "join.j2_chained_probe", "hash_join_chained_probe", JoinKeyShape::EQUI_ONLY},
    {TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED, "join.j3_radix_partitioned", "hash_join_radix_partitioned", JoinKeyShape::EQUI_ONLY},
    {TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM, "join.j4_semi_bloom", "hash_join_semi_bloom", JoinKeyShape::EQUI_REQUIRED},
    {TENZZA_JOIN_VARIANT_J5_RANGE_NLJ, "join.j5_range_nlj", "hash_join_range_nlj", JoinKeyShape::ANY},
    {TENZZA_JOIN_VARIANT_J6_SKEW_COOP, "join.j6_skew_coop", "hash_join_skew_coop", JoinKeyShape::EQUI_REQUIRED},
    {TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE, "join.j7_sort_merge_range", "hash_join_sort_merge_range", JoinKeyShape::ANY},
    {TENZZA_JOIN_VARIANT_J8_ASOF, "join.j8_asof", "hash_join_asof", JoinKeyShape::ANY}
};

const JoinVariantInfo *FindJoinVariant(int32_t hint) {
    for (const auto &entry : kJoinVariants) {
        if (static_cast<int32_t>(entry.variant) == hint) return &entry;
    }
    return nullptr;
}

bool ExtractColumnIndexFromExpr(const Expression &expr, uint32_t &out_col_idx) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const auto &bref = expr.Cast<BoundReferenceExpression>();
        out_col_idx = static_cast<uint32_t>(bref.index);
        return true;
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &colref = expr.Cast<BoundColumnRefExpression>();
        out_col_idx = static_cast<uint32_t>(colref.binding.column_index);
        return true;
    }
    return false;
}

uint32_t EncodeOrderFlags(const BoundOrderByNode &node) {
    uint32_t flags = (node.type == OrderType::DESCENDING)
                         ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                         : static_cast<uint32_t>(TENZZA_ORDER_ASC);
    if (node.null_order == OrderByNullType::NULLS_LAST) {
        flags |= static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
    } else {
        flags |= static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST);
    }
    return flags;
}

bool TryExtractConstantInt64(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &val = expr.Cast<BoundConstantExpression>().value;
    if (val.IsNull()) {
        return false;
    }
    switch (val.type().id()) {
    case LogicalTypeId::TINYINT:
        out_val = static_cast<int64_t>(val.GetValue<int8_t>());
        return true;
    case LogicalTypeId::SMALLINT:
        out_val = static_cast<int64_t>(val.GetValue<int16_t>());
        return true;
    case LogicalTypeId::INTEGER:
        out_val = static_cast<int64_t>(val.GetValue<int32_t>());
        return true;
    case LogicalTypeId::BIGINT:
        out_val = val.GetValue<int64_t>();
        return true;
    case LogicalTypeId::UTINYINT:
        out_val = static_cast<int64_t>(val.GetValue<uint8_t>());
        return true;
    case LogicalTypeId::USMALLINT:
        out_val = static_cast<int64_t>(val.GetValue<uint16_t>());
        return true;
    case LogicalTypeId::UINTEGER:
        out_val = static_cast<int64_t>(val.GetValue<uint32_t>());
        return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = val.GetValue<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out_val = static_cast<int64_t>(u);
        return true;
    }
    case LogicalTypeId::DOUBLE: {
        const double dv = val.GetValue<double>();
        int64_t bits = 0;
        std::memcpy(&bits, &dv, sizeof(bits));
        out_val = bits;
        return true;
    }
    case LogicalTypeId::FLOAT: {
        const float fv = val.GetValue<float>();
        uint32_t bits = 0;
        std::memcpy(&bits, &fv, sizeof(bits));
        out_val = static_cast<int64_t>(bits);
        return true;
    }
    case LogicalTypeId::BOOLEAN:
        out_val = val.GetValue<bool>() ? 1 : 0;
        return true;
    default:
        return false;
    }
}

void CollectDelimSubtreeNodes(const LogicalOperator &op,
                              uint32_t &delim_get_count,
                              uint32_t &dummy_scan_count,
                              std::vector<idx_t> &delim_table_indices) {
    if (op.type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        const auto &dget = op.Cast<LogicalDelimGet>();
        ++delim_get_count;
        delim_table_indices.push_back(dget.table_index);
    } else if (op.type == LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
        ++dummy_scan_count;
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            CollectDelimSubtreeNodes(*op.children[i], delim_get_count,
                                     dummy_scan_count, delim_table_indices);
        }
    }
}

uint32_t CountMatchingCteRefs(const LogicalOperator &op, idx_t target_cte_index) {
    uint32_t count = 0;
    if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
        const auto &ref = op.Cast<LogicalCTERef>();
        if (ref.cte_index == target_cte_index) {
            ++count;
        }
    }
    for (size_t i = 0; i < op.children.size(); ++i) {
        if (op.children[i]) {
            count += CountMatchingCteRefs(*op.children[i], target_cte_index);
        }
    }
    return count;
}

uint64_t ReadEstimatedCardinality(const LogicalOperator *op) {
    if (!op || !op->has_estimated_cardinality) {
        return 0ULL;
    }
    return static_cast<uint64_t>(op->estimated_cardinality);
}

TenzzaJoinVariant RecommendEquiJoinVariant(TenzzaJoinKind join_kind, uint64_t build_cardinality,
                                         size_t num_conditions, bool has_non_equi) {
    if (num_conditions <= TENZZA_JOIN_MAX_KEYS &&
        (join_kind == TENZZA_JOIN_SEMI || join_kind == TENZZA_JOIN_ANTI || join_kind == TENZZA_JOIN_MARK)) {
        return TENZZA_JOIN_VARIANT_J4_SEMI_BLOOM;
    }
    if (has_non_equi && num_conditions <= TENZZA_JOIN_MAX_KEYS) return TENZZA_JOIN_VARIANT_J6_SKEW_COOP;
    // Mirror the default core dispatch. The native side rechecks actual rows
    // after filtering and may choose partitioning under memory pressure.
    if (build_cardinality > 0 && build_cardinality <= 4096ULL) {
        return TENZZA_JOIN_VARIANT_J1_SMEM_BROADCAST;
    }
    if (build_cardinality > 2000000ULL) {
        return TENZZA_JOIN_VARIANT_J3_RADIX_PARTITIONED;
    }
    return TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
}

bool CheckTypesForNonBinaryCollation(const vector<LogicalType> &types,
                                     std::string &found_collation) {
    for (size_t i = 0; i < types.size(); ++i) {
        if (HasNonBinaryVarcharCollationInType(types[i], found_collation)) {
            return true;
        }
    }
    return false;
}

bool IsGroupsBoundary(WindowBoundary b) {
    return b == WindowBoundary::CURRENT_ROW_GROUPS ||
           b == WindowBoundary::EXPR_PRECEDING_GROUPS ||
           b == WindowBoundary::EXPR_FOLLOWING_GROUPS;
}

bool IsRangeOffsetBoundary(WindowBoundary b) {
    return b == WindowBoundary::EXPR_PRECEDING_RANGE ||
           b == WindowBoundary::EXPR_FOLLOWING_RANGE;
}

// Extracts a strictly non-negative constant integral row offset for bounded ROWS frames.
// Unwraps safe integer-to-integer casts (e.g., DuckDB's binder cast to BIGINT).
// Fails closed on dynamic column/expression bounds, NULL, non-integral types, or negative offsets.
bool TryExtractNonNegativeConstRowsOffset(const Expression &expr, int64_t &out_offset,
                                          std::string &fail_reason_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &cast = expr.Cast<BoundCastExpression>();
        if (!cast.try_cast && cast.child && expr.return_type.IsIntegral() &&
            cast.child->return_type.IsIntegral()) {
            return TryExtractNonNegativeConstRowsOffset(*cast.child, out_offset, fail_reason_out);
        }
        fail_reason_out = "non-integral or dynamic cast in bounded ROWS window frame offset";
        return false;
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        fail_reason_out = "dynamic/non-constant bounded ROWS window frame offset is unsupported";
        return false;
    }
    const Value &val = expr.Cast<BoundConstantExpression>().value;
    if (val.IsNull()) {
        fail_reason_out = "NULL bounded ROWS window frame offset is unsupported";
        return false;
    }
    int64_t parsed = 0;
    switch (val.type().id()) {
    case LogicalTypeId::TINYINT:
        parsed = static_cast<int64_t>(val.GetValue<int8_t>());
        break;
    case LogicalTypeId::SMALLINT:
        parsed = static_cast<int64_t>(val.GetValue<int16_t>());
        break;
    case LogicalTypeId::INTEGER:
        parsed = static_cast<int64_t>(val.GetValue<int32_t>());
        break;
    case LogicalTypeId::BIGINT:
        parsed = val.GetValue<int64_t>();
        break;
    case LogicalTypeId::UTINYINT:
        parsed = static_cast<int64_t>(val.GetValue<uint8_t>());
        break;
    case LogicalTypeId::USMALLINT:
        parsed = static_cast<int64_t>(val.GetValue<uint16_t>());
        break;
    case LogicalTypeId::UINTEGER:
        parsed = static_cast<int64_t>(val.GetValue<uint32_t>());
        break;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = val.GetValue<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            fail_reason_out = "bounded ROWS window frame offset overflows int64";
            return false;
        }
        parsed = static_cast<int64_t>(u);
        break;
    }
    case LogicalTypeId::HUGEINT: {
        const hugeint_t h = val.GetValue<hugeint_t>();
        if (h < hugeint_t(0) || h > hugeint_t(std::numeric_limits<int64_t>::max())) {
            fail_reason_out = "bounded ROWS window frame offset out of non-negative int64 range";
            return false;
        }
        parsed = static_cast<int64_t>(h.lower);
        break;
    }
    default:
        fail_reason_out = "non-integer bounded ROWS window frame offset is unsupported";
        return false;
    }
    if (parsed < 0) {
        fail_reason_out = "negative bounded ROWS window frame offset is unsupported";
        return false;
    }
    out_offset = parsed;
    return true;
}

} // namespace

// ============================================================================
// Mapping & Collation Validation Helpers
// ============================================================================

bool TryMapDuckDbJoinType(JoinType join_type, TenzzaJoinKind &out_kind,
                          bool &out_flipped_sides) {
    out_flipped_sides = false;
    switch (join_type) {
    case JoinType::INNER:
        out_kind = TENZZA_JOIN_INNER;
        return true;
    case JoinType::LEFT:
        out_kind = TENZZA_JOIN_LEFT;
        return true;
    case JoinType::RIGHT:
        out_kind = TENZZA_JOIN_RIGHT;
        return true;
    case JoinType::OUTER:
        out_kind = TENZZA_JOIN_FULL;
        return true;
    case JoinType::SEMI:
        out_kind = TENZZA_JOIN_SEMI;
        return true;
    case JoinType::ANTI:
        out_kind = TENZZA_JOIN_ANTI;
        return true;
    case JoinType::MARK:
        out_kind = TENZZA_JOIN_MARK;
        return true;
    case JoinType::SINGLE:
        out_kind = TENZZA_JOIN_SINGLE;
        return true;
    case JoinType::RIGHT_SEMI:
        out_kind = TENZZA_JOIN_SEMI;
        out_flipped_sides = true;
        return true;
    case JoinType::RIGHT_ANTI:
        out_kind = TENZZA_JOIN_ANTI;
        out_flipped_sides = true;
        return true;
    default:
        return false;
    }
}

bool TryMapDuckDbComparisonToJoinRangeOp(ExpressionType cmp, TenzzaJoinRangeOp &out_op,
                                         bool &out_null_safe) {
    // The ABI's is_not_distinct_from bit controls two-valued NULL semantics
    // for both EQ (IS NOT DISTINCT FROM) and NEQ (IS DISTINCT FROM).
    out_null_safe = cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM ||
                    cmp == ExpressionType::COMPARE_DISTINCT_FROM;
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
        out_op = TENZZA_JOIN_CMP_EQ;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        out_op = TENZZA_JOIN_CMP_LT;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        out_op = TENZZA_JOIN_CMP_LE;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        out_op = TENZZA_JOIN_CMP_GT;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        out_op = TENZZA_JOIN_CMP_GE;
        return true;
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_DISTINCT_FROM:
        out_op = TENZZA_JOIN_CMP_NEQ;
        return true;
    default:
        return false;
    }
}

const char *JoinVariantToRegistryId(TenzzaJoinVariant variant) {
    const auto *entry = FindJoinVariant(variant);
    return entry ? entry->id : "";
}

const char *JoinVariantToFamily(TenzzaJoinVariant variant) {
    const auto *entry = FindJoinVariant(variant);
    return entry ? entry->family : "";
}

bool TryParseForcedJoinVariant(const std::string &forced, int32_t &out_hint) {
    for (const auto &entry : kJoinVariants) {
        if (forced == entry.id) {
            out_hint = entry.variant;
            return true;
        }
    }
    out_hint = TENZZA_JOIN_VARIANT_AUTO;
    return false;
}

bool JoinVariantSupportsKeys(int32_t hint, bool has_equi, bool has_non_equi, size_t num_conditions) {
    const auto *entry = FindJoinVariant(hint);
    if (!entry || num_conditions > UINT32_MAX) return false;
    // Wider bundles use a dynamic hash prefix with key-level comparisons on
    // matching candidates. The specialized kernels retain their fixed capacity.
    if (num_conditions > TENZZA_JOIN_MAX_KEYS) return has_equi && entry->keys == JoinKeyShape::EQUI_ONLY;
    switch (entry->keys) {
    case JoinKeyShape::EQUI_ONLY: return has_equi && !has_non_equi;
    case JoinKeyShape::EQUI_REQUIRED: return has_equi;
    case JoinKeyShape::ANY: return true;
    }
    return false;
}

bool IsCoreJoinVariant(int32_t hint) {
    const auto *entry = FindJoinVariant(hint);
    return entry && entry->keys == JoinKeyShape::EQUI_ONLY;
}

bool SupportsJoinKeyLayout(TenzzaJoinKind kind, size_t count, bool has_equi, bool has_residual,
                           bool ordinary_equality) {
    // Dynamic core MARK has a global build-NULL flag. Correlated comparisons
    // need the spec path to test NULL candidates in the appropriate group.
    if (count <= TENZZA_JOIN_MAX_KEYS) return true;
    return count <= UINT32_MAX && has_equi && !has_residual &&
           (kind != TENZZA_JOIN_MARK || ordinary_equality);
}

bool SupportsJoinConditions(const LogicalComparisonJoin &join) {
    TenzzaJoinKind kind = TENZZA_JOIN_INNER;
    bool flipped = false;
    if (!TryMapDuckDbJoinType(join.join_type, kind, flipped)) return false;
    bool has_equi = false, ordinary_equality = true;
    for (const auto &condition : join.conditions) {
        TenzzaJoinRangeOp op = TENZZA_JOIN_CMP_EQ;
        bool null_safe = false;
        if (!condition.left || !condition.right ||
            !TryMapDuckDbComparisonToJoinRangeOp(condition.comparison, op, null_safe)) return false;
        has_equi |= op == TENZZA_JOIN_CMP_EQ;
        ordinary_equality &= op == TENZZA_JOIN_CMP_EQ && !null_safe;
    }
    return SupportsJoinKeyLayout(kind, join.conditions.size(), has_equi, join.predicate != nullptr,
                                 ordinary_equality);
}

const char *SetOpKindToName(TenzzaSetOpKind kind) {
    switch (kind) {
    case TENZZA_SETOP_UNION:
        return "UNION";
    case TENZZA_SETOP_UNION_ALL:
        return "UNION_ALL";
    case TENZZA_SETOP_INTERSECT:
        return "INTERSECT";
    case TENZZA_SETOP_INTERSECT_ALL:
        return "INTERSECT_ALL";
    case TENZZA_SETOP_EXCEPT:
        return "EXCEPT";
    case TENZZA_SETOP_EXCEPT_ALL:
        return "EXCEPT_ALL";
    default:
        return "UNKNOWN_SET_OP";
    }
}

const char *WindowFrameKindToName(TenzzaWindowFrameKind kind) {
    switch (kind) {
    case TENZZA_WIN_FRAME_FULL_PARTITION:
        return "FULL_PARTITION";
    case TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT:
        return "ROWS_UNBOUNDED_TO_CURRENT";
    case TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT:
        return "RANGE_UNBOUNDED_TO_CURRENT";
    case TENZZA_WIN_FRAME_ROWS_BOUNDED:
        return "ROWS_BOUNDED";
    case TENZZA_WIN_FRAME_UNSUPPORTED:
    default:
        return "UNSUPPORTED";
    }
}

const char *WindowBoundKindToName(TenzzaWindowBoundKind kind) {
    switch (kind) {
    case TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING:
        return "UNBOUNDED_PRECEDING";
    case TENZZA_WIN_BOUND_PRECEDING:
        return "PRECEDING";
    case TENZZA_WIN_BOUND_CURRENT_ROW:
        return "CURRENT_ROW";
    case TENZZA_WIN_BOUND_FOLLOWING:
        return "FOLLOWING";
    case TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING:
        return "UNBOUNDED_FOLLOWING";
    default:
        return "UNKNOWN_BOUND";
    }
}

bool HasNonBinaryVarcharCollationInType(const LogicalType &type,
                                        std::string &found_collation) {
    if (type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    const std::string raw = StringType::GetCollation(type);
    const std::string lowered = StringUtil::Lower(raw);
    if (!lowered.empty() && lowered != "binary" && lowered != "posix" && lowered != "c") {
        found_collation = raw;
        return true;
    }
    return false;
}

bool HasNonBinaryVarcharCollationInExpr(const Expression &expr,
                                        std::string &found_collation) {
    if (HasNonBinaryVarcharCollationInType(expr.return_type, found_collation)) {
        return true;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(
        expr, [&](const Expression &child) {
            if (!found && HasNonBinaryVarcharCollationInExpr(child, found_collation)) {
                found = true;
            }
        });
    return found;
}

// ============================================================================
// Window Frame & Function Classifiers
// ============================================================================

bool TryParseBoundedRowsFrame(const BoundWindowExpression &expr,
                              TenzzaWindowBoundedFrameSpec &out_bounds,
                              std::string &fail_reason_out) {
    std::memset(&out_bounds, 0, sizeof(out_bounds));
    fail_reason_out.clear();

    // Parse start bound (ROWS-compatible only; UNBOUNDED FOLLOWING cannot be a start bound).
    switch (expr.start) {
    case WindowBoundary::UNBOUNDED_PRECEDING:
        if (expr.start_expr != nullptr) {
            fail_reason_out = "unexpected start_expr on UNBOUNDED PRECEDING frame bound";
            return false;
        }
        out_bounds.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING);
        out_bounds.start_offset = 0;
        break;
    case WindowBoundary::EXPR_PRECEDING_ROWS:
        if (!expr.start_expr) {
            fail_reason_out = "missing start_expr on ROWS PRECEDING frame bound";
            return false;
        }
        out_bounds.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_PRECEDING);
        if (!TryExtractNonNegativeConstRowsOffset(*expr.start_expr, out_bounds.start_offset,
                                                  fail_reason_out)) {
            return false;
        }
        break;
    case WindowBoundary::CURRENT_ROW_ROWS:
        if (expr.start_expr != nullptr) {
            fail_reason_out = "unexpected start_expr on ROWS CURRENT ROW frame bound";
            return false;
        }
        out_bounds.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
        out_bounds.start_offset = 0;
        break;
    case WindowBoundary::EXPR_FOLLOWING_ROWS:
        if (!expr.start_expr) {
            fail_reason_out = "missing start_expr on ROWS FOLLOWING frame bound";
            return false;
        }
        out_bounds.start_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_FOLLOWING);
        if (!TryExtractNonNegativeConstRowsOffset(*expr.start_expr, out_bounds.start_offset,
                                                  fail_reason_out)) {
            return false;
        }
        break;
    default:
        fail_reason_out = "unsupported start boundary in bounded ROWS window frame";
        return false;
    }

    // Parse end bound (ROWS-compatible only; UNBOUNDED PRECEDING cannot be an end bound).
    switch (expr.end) {
    case WindowBoundary::EXPR_PRECEDING_ROWS:
        if (!expr.end_expr) {
            fail_reason_out = "missing end_expr on ROWS PRECEDING frame bound";
            return false;
        }
        out_bounds.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_PRECEDING);
        if (!TryExtractNonNegativeConstRowsOffset(*expr.end_expr, out_bounds.end_offset,
                                                  fail_reason_out)) {
            return false;
        }
        break;
    case WindowBoundary::CURRENT_ROW_ROWS:
        if (expr.end_expr != nullptr) {
            fail_reason_out = "unexpected end_expr on ROWS CURRENT ROW frame bound";
            return false;
        }
        out_bounds.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_CURRENT_ROW);
        out_bounds.end_offset = 0;
        break;
    case WindowBoundary::EXPR_FOLLOWING_ROWS:
        if (!expr.end_expr) {
            fail_reason_out = "missing end_expr on ROWS FOLLOWING frame bound";
            return false;
        }
        out_bounds.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_FOLLOWING);
        if (!TryExtractNonNegativeConstRowsOffset(*expr.end_expr, out_bounds.end_offset,
                                                  fail_reason_out)) {
            return false;
        }
        break;
    case WindowBoundary::UNBOUNDED_FOLLOWING:
        if (expr.end_expr != nullptr) {
            fail_reason_out = "unexpected end_expr on UNBOUNDED FOLLOWING frame bound";
            return false;
        }
        out_bounds.end_kind = static_cast<int32_t>(TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING);
        out_bounds.end_offset = 0;
        break;
    default:
        fail_reason_out = "unsupported end boundary in bounded ROWS window frame";
        return false;
    }

    return true;
}

TenzzaWindowFrameKind ClassifyWindowFrame(const BoundWindowExpression &expr,
                                           TenzzaWindowBoundedFrameSpec &out_bounds,
                                           bool &out_has_bounded_frame,
                                           std::string &fail_reason_out) {
    std::memset(&out_bounds, 0, sizeof(out_bounds));
    out_has_bounded_frame = false;
    fail_reason_out.clear();

    if (IsWholePartitionAggViaGroupedExec(expr, fail_reason_out)) {
        return TENZZA_WIN_FRAME_FULL_PARTITION;
    }
    if (ShouldExecuteViaFramedWindowOnGpu(expr, fail_reason_out)) {
        return TENZZA_WIN_FRAME_FULL_PARTITION;
    }
    if (expr.exclude_clause != WindowExcludeMode::NO_OTHER) {
        fail_reason_out = "window EXCLUDE clause is unsupported on native GPU window engine";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }
    if (expr.ignore_nulls) {
        fail_reason_out = "window IGNORE NULLS modifier is unsupported on native GPU window engine";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }
    if (expr.filter_expr != nullptr) {
        fail_reason_out = "window FILTER clause is unsupported on native GPU window engine";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }
    if (expr.distinct) {
        const bool is_full_partition =
            (expr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
             expr.end == WindowBoundary::UNBOUNDED_FOLLOWING &&
             expr.start_expr == nullptr && expr.end_expr == nullptr) ||
            (expr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
             expr.end == WindowBoundary::CURRENT_ROW_RANGE &&
             expr.start_expr == nullptr && expr.end_expr == nullptr && expr.orders.empty());
        bool distinct_ok = false;
        if (is_full_partition && expr.type == ExpressionType::WINDOW_AGGREGATE &&
            expr.aggregate != nullptr && expr.children.size() == 1u && expr.children[0] != nullptr) {
            const std::string wname = StringUtil::Lower(expr.aggregate->name);
            const LogicalType &arg_t = expr.children[0]->return_type;
            const LogicalTypeId ret_id = expr.return_type.id();
            if (wname == "count" || wname == "min" || wname == "max") {
                distinct_ok = true;
            } else if (wname == "sum" || wname == "sum_no_overflow") {
                distinct_ok = !ResolveColumnType(arg_t).UsesKeyEncoding();
            } else if (wname == "avg") {
                if (ret_id == LogicalTypeId::TIME || ret_id == LogicalTypeId::TIMESTAMP ||
                    ret_id == LogicalTypeId::TIMESTAMP_TZ) {
                    distinct_ok = (arg_t.id() == ret_id);
                } else if (ret_id == LogicalTypeId::DOUBLE) {
                    distinct_ok = !ResolveColumnType(arg_t).UsesKeyEncoding();
                }
            }
        }
        if (!distinct_ok) {
            fail_reason_out =
                "window DISTINCT aggregate is only supported for whole-partition COUNT/SUM/AVG/MIN/MAX";
            return TENZZA_WIN_FRAME_UNSUPPORTED;
        }
    }
    if (!expr.arg_orders.empty()) {
        fail_reason_out = "window argument ORDER BY is unsupported on native GPU window engine";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }
    if (IsGroupsBoundary(expr.start) || IsGroupsBoundary(expr.end)) {
        fail_reason_out = "GROUPS window frame mode is unsupported on native GPU window engine";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }
    if (IsRangeOffsetBoundary(expr.start) || IsRangeOffsetBoundary(expr.end)) {
        fail_reason_out =
            "bounded RANGE PRECEDING/FOLLOWING window frame offsets are unsupported on native GPU window engine";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }

    if (expr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
        expr.end == WindowBoundary::UNBOUNDED_FOLLOWING &&
        expr.start_expr == nullptr && expr.end_expr == nullptr) {
        return TENZZA_WIN_FRAME_FULL_PARTITION;
    }
    if (expr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
        expr.end == WindowBoundary::CURRENT_ROW_ROWS &&
        expr.start_expr == nullptr && expr.end_expr == nullptr) {
        return TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT;
    }
    if (expr.start == WindowBoundary::UNBOUNDED_PRECEDING &&
        expr.end == WindowBoundary::CURRENT_ROW_RANGE &&
        expr.start_expr == nullptr && expr.end_expr == nullptr) {
        // Without an ORDER BY clause, SQL RANGE UNBOUNDED PRECEDING TO CURRENT ROW
        // treats all rows within the partition as peers (equivalent to FULL_PARTITION).
        if (expr.orders.empty()) {
            return TENZZA_WIN_FRAME_FULL_PARTITION;
        }
        return TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT;
    }

    if (expr.start == WindowBoundary::CURRENT_ROW_RANGE ||
        expr.end == WindowBoundary::CURRENT_ROW_RANGE) {
        fail_reason_out = "unsupported RANGE window frame boundary combination";
        return TENZZA_WIN_FRAME_UNSUPPORTED;
    }

    if (TryParseBoundedRowsFrame(expr, out_bounds, fail_reason_out)) {
        out_has_bounded_frame = true;
        return TENZZA_WIN_FRAME_ROWS_BOUNDED;
    }
    if (fail_reason_out.empty()) {
        fail_reason_out = "unsupported window frame boundary combination";
    }
    return TENZZA_WIN_FRAME_UNSUPPORTED;
}

TenzzaWindowFrameKind ClassifyWindowFrame(const BoundWindowExpression &expr,
                                           std::string &fail_reason_out) {
    TenzzaWindowBoundedFrameSpec ignored_bounds;
    bool ignored_has_bounded = false;
    return ClassifyWindowFrame(expr, ignored_bounds, ignored_has_bounded, fail_reason_out);
}

bool TryMapWindowFunctionKind(const BoundWindowExpression &expr,
                              TenzzaWindowFunc &out_func,
                              std::string &fail_reason_out) {
    fail_reason_out.clear();
    switch (expr.type) {
    case ExpressionType::WINDOW_ROW_NUMBER:
        out_func = TENZZA_WIN_ROW_NUMBER;
        return true;
    case ExpressionType::WINDOW_RANK:
        out_func = TENZZA_WIN_RANK;
        return true;
    case ExpressionType::WINDOW_RANK_DENSE:
        out_func = TENZZA_WIN_DENSE_RANK;
        return true;
    case ExpressionType::WINDOW_PERCENT_RANK:
        out_func = TENZZA_WIN_PERCENT_RANK;
        return true;
    case ExpressionType::WINDOW_CUME_DIST:
        out_func = TENZZA_WIN_CUME_DIST;
        return true;
    case ExpressionType::WINDOW_NTILE:
    case ExpressionType::WINDOW_NTH_VALUE: {
        const bool tile = expr.type == ExpressionType::WINDOW_NTILE;
        const size_t nargs = tile ? 1u : 2u;
        if (expr.children.size() != nargs || !expr.children.back() ||
            expr.children.back()->return_type.id() != LogicalTypeId::BIGINT) {
            fail_reason_out = "NTILE and NTH_VALUE require a BIGINT position argument";
            return false;
        }
        out_func = tile ? TENZZA_WIN_NTILE : TENZZA_WIN_NTH_ROW_ID;
        return true;
    }
    case ExpressionType::WINDOW_LAG:
    case ExpressionType::WINDOW_LEAD:
        if (expr.offset_expr && expr.offset_expr->return_type.id() != LogicalTypeId::SQLNULL &&
            !expr.offset_expr->return_type.IsIntegral()) {
            fail_reason_out = "LAG/LEAD offset must bind to an integral value";
            return false;
        }
        out_func = expr.type == ExpressionType::WINDOW_LAG ? TENZZA_WIN_LAG : TENZZA_WIN_LEAD;
        return true;
    case ExpressionType::WINDOW_FIRST_VALUE:
        out_func = TENZZA_WIN_FIRST_VALUE;
        return true;
    case ExpressionType::WINDOW_LAST_VALUE:
        out_func = TENZZA_WIN_LAST_VALUE;
        return true;
    case ExpressionType::WINDOW_AGGREGATE: {
        if (!expr.aggregate) {
            fail_reason_out = "missing bound aggregate function in window expression";
            return false;
        }
        std::string wp_fail;
        if (IsWholePartitionAggViaGroupedExec(expr, wp_fail) ||
            ShouldExecuteViaFramedWindowOnGpu(expr, wp_fail)) {
            out_func = TENZZA_WIN_COUNT;
            return true;
        }
        const std::string name = StringUtil::Lower(expr.aggregate->name);
        if (name == "count_star" || (name == "count" && expr.children.empty())) {
            out_func = TENZZA_WIN_COUNT_STAR;
            return true;
        }
        if (name == "count") {
            out_func = TENZZA_WIN_COUNT;
            return true;
        }
        if (name == "avg" && !expr.children.empty() && expr.children[0]->return_type == expr.return_type) {
            if (expr.return_type.id() == LogicalTypeId::TIME_TZ) {
                out_func = TENZZA_WIN_AVG_TIME_TZ;
                return true;
            }
            if (expr.return_type.id() == LogicalTypeId::INTERVAL) {
                out_func = TENZZA_WIN_AVG_INTERVAL;
                return true;
            }
        }
        if ((name == "sum" || name == "sum_no_overflow" || name == "avg") &&
            !expr.children.empty() && ResolveColumnType(expr.children[0]->return_type).UsesKeyEncoding()) {
            fail_reason_out = "GPU window " + name + " requires a typed accumulator for " +
                              expr.children[0]->return_type.ToString();
            return false;
        }
        if (name == "sum" || name == "sum_no_overflow") {
            const LogicalTypeId tid = expr.return_type.id();
            out_func = (tid == LogicalTypeId::FLOAT || tid == LogicalTypeId::DOUBLE)
                           ? TENZZA_WIN_SUM_F64
                           : TENZZA_WIN_SUM_I128;
            return true;
        }
        if (name == "avg") {
            out_func = TENZZA_WIN_AVG;
            return true;
        }
        if (name == "min") {
            out_func = TENZZA_WIN_MIN;
            return true;
        }
        if (name == "max") {
            out_func = TENZZA_WIN_MAX;
            return true;
        }
        fail_reason_out = "unsupported window aggregate function: " + name;
        return false;
    }
    default:
        fail_reason_out = "unsupported window function expression type";
        return false;
    }
}

bool TryMatchWindowQualifyTopK(const LogicalFilter &filter,
                               WindowQualifyTopKMatch &out_match) {
    out_match = WindowQualifyTopKMatch();
    if (filter.children.size() != 1u || !filter.children[0]) {
        return false;
    }

    // Peel 0..4 LogicalProjection layers between QUALIFY FILTER and LOGICAL_WINDOW.
    std::vector<const LogicalProjection *> proj_chain;
    const LogicalOperator *cur_op = filter.children[0].get();
    while (cur_op != nullptr && cur_op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
           proj_chain.size() < 4u) {
        const auto &proj = cur_op->Cast<LogicalProjection>();
        if (proj.children.size() != 1u || !proj.children[0]) {
            return false;
        }
        proj_chain.push_back(&proj);
        cur_op = proj.children[0].get();
    }
    if (!cur_op || cur_op->type != LogicalOperatorType::LOGICAL_WINDOW) {
        return false;
    }
    const LogicalWindow &win = cur_op->Cast<LogicalWindow>();
    if (win.expressions.empty()) {
        return false;
    }

    auto resolve_window_col = [&](const Expression &col_expr, idx_t &widx_out) -> bool {
        const Expression *cur = &col_expr;
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                return false;
            }
            const auto &cr = cur->Cast<BoundColumnRefExpression>();
            const LogicalProjection *proj = proj_chain[p];
            if (cr.binding.table_index != proj->table_index ||
                cr.binding.column_index >= proj->expressions.size() ||
                !proj->expressions[cr.binding.column_index]) {
                return false;
            }
            cur = proj->expressions[cr.binding.column_index].get();
        }
        if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        const auto &inner = cur->Cast<BoundColumnRefExpression>();
        if (inner.binding.table_index != win.window_index ||
            inner.binding.column_index >= win.expressions.size()) {
            return false;
        }
        widx_out = inner.binding.column_index;
        return true;
    };

    auto try_record_candidate = [&](size_t fi, idx_t widx, int64_t k_val, bool strict_lt) {
        if (k_val <= 0 || (strict_lt && k_val <= 1)) {
            return;
        }
        if (!win.expressions[widx] ||
            win.expressions[widx]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            return;
        }
        const auto &wexpr = win.expressions[widx]->Cast<BoundWindowExpression>();
        TenzzaWindowFunc func_kind = TENZZA_WIN_ROW_NUMBER;
        std::string ignored_fail;
        if (!TryMapWindowFunctionKind(wexpr, func_kind, ignored_fail)) {
            return;
        }
        if (func_kind != TENZZA_WIN_ROW_NUMBER && func_kind != TENZZA_WIN_RANK &&
            func_kind != TENZZA_WIN_DENSE_RANK) {
            return;
        }
        if (ClassifyWindowFrame(wexpr, ignored_fail) == TENZZA_WIN_FRAME_UNSUPPORTED) {
            return;
        }
        const int64_t cand_eff_hi = strict_lt ? (k_val - 1) : k_val;
        if (out_match.matched) {
            const int64_t prev_eff_hi =
                out_match.strict_lt ? (out_match.qualify_k - 1) : out_match.qualify_k;
            if (cand_eff_hi >= prev_eff_hi) {
                return;
            }
        }
        out_match.matched = true;
        out_match.window_op = &win;
        out_match.window_expr_idx = widx;
        out_match.filter_expr_idx = static_cast<idx_t>(fi);
        out_match.func_kind = func_kind;
        out_match.qualify_k = k_val;
        out_match.strict_lt = strict_lt;
    };

    // Flatten BOUND_CONJUNCTION_AND recursively so compound predicates such as
    // `WHERE rn >= 1 AND rn <= 5` or `rn <= 10 AND extra_pred` extract the rank Top-K bound
    // cleanly while preserving residual conjuncts for post-pruning evaluation.
    std::vector<std::pair<size_t, const Expression *>> flat_conjuncts;
    flat_conjuncts.reserve(filter.expressions.size());
    std::vector<std::pair<size_t, const Expression *>> stack;
    for (size_t fi = 0u; fi < filter.expressions.size(); ++fi) {
        if (!filter.expressions[fi]) {
            continue;
        }
        stack.push_back(std::make_pair(fi, filter.expressions[fi].get()));
        while (!stack.empty()) {
            const std::pair<size_t, const Expression *> item = stack.back();
            stack.pop_back();
            if (item.second->GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
                const auto &conj = item.second->Cast<BoundConjunctionExpression>();
                if (conj.type == ExpressionType::CONJUNCTION_AND) {
                    for (size_t ci = conj.children.size(); ci > 0u; --ci) {
                        if (conj.children[ci - 1u]) {
                            stack.push_back(std::make_pair(item.first, conj.children[ci - 1u].get()));
                        }
                    }
                    continue;
                }
            }
            flat_conjuncts.push_back(item);
        }
    }

    for (size_t idx = 0u; idx < flat_conjuncts.size(); ++idx) {
        const size_t fi = flat_conjuncts[idx].first;
        const Expression *fexpr = flat_conjuncts[idx].second;
        const ExpressionClass cls = fexpr->GetExpressionClass();

        // Match `rank BETWEEN lo AND hi` (including BETWEEN 1 AND K).
        if (cls == ExpressionClass::BOUND_BETWEEN) {
            const auto &bet = fexpr->Cast<BoundBetweenExpression>();
            if (!bet.input || !bet.lower || !bet.upper) {
                continue;
            }
            idx_t widx = 0;
            if (!resolve_window_col(*bet.input, widx)) {
                continue;
            }
            const Expression *lo_expr = bet.lower.get();
            while (lo_expr && lo_expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
                const auto &cast = lo_expr->Cast<BoundCastExpression>();
                if (cast.try_cast || !cast.child || !lo_expr->return_type.IsIntegral() ||
                    !cast.child->return_type.IsIntegral()) {
                    lo_expr = nullptr;
                    break;
                }
                lo_expr = cast.child.get();
            }
            if (!lo_expr || !lo_expr->return_type.IsIntegral()) {
                continue;
            }
            int64_t lo_val = 0;
            int64_t hi_val = 0;
            std::string ignored_fail;
            if (!TryExtractConstantInt64(*lo_expr, lo_val) ||
                !TryExtractNonNegativeConstRowsOffset(*bet.upper, hi_val, ignored_fail)) {
                continue;
            }
            if (!bet.lower_inclusive && lo_val == std::numeric_limits<int64_t>::max()) {
                continue;
            }
            const int64_t eff_lo = bet.lower_inclusive ? lo_val : (lo_val + 1);
            const int64_t eff_hi = bet.upper_inclusive ? hi_val : (hi_val - 1);
            if (eff_lo > eff_hi) {
                continue;
            }
            try_record_candidate(fi, widx, hi_val, !bet.upper_inclusive);
            continue;
        }

        if (cls != ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const auto &cmp = fexpr->Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) {
            continue;
        }
        const Expression *col_side = nullptr;
        const Expression *const_side = nullptr;
        ExpressionType normalized_cmp = cmp.type;
        if (cmp.left->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            col_side = cmp.left.get();
            const_side = cmp.right.get();
        } else if (cmp.right->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            col_side = cmp.right.get();
            const_side = cmp.left.get();
            if (normalized_cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                normalized_cmp = ExpressionType::COMPARE_LESSTHANOREQUALTO;
            } else if (normalized_cmp == ExpressionType::COMPARE_GREATERTHAN) {
                normalized_cmp = ExpressionType::COMPARE_LESSTHAN;
            } else if (normalized_cmp != ExpressionType::COMPARE_EQUAL) {
                continue;
            }
        } else {
            continue;
        }

        if (normalized_cmp != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            normalized_cmp != ExpressionType::COMPARE_LESSTHAN &&
            normalized_cmp != ExpressionType::COMPARE_EQUAL) {
            continue;
        }

        idx_t widx = 0;
        if (!resolve_window_col(*col_side, widx)) {
            continue;
        }
        int64_t k_val = 0;
        std::string ignored_fail;
        if (!TryExtractNonNegativeConstRowsOffset(*const_side, k_val, ignored_fail)) {
            continue;
        }
        try_record_candidate(fi, widx, k_val, normalized_cmp == ExpressionType::COMPARE_LESSTHAN);
    }
    return out_match.matched;
}

bool TryMapSetOpKind(LogicalOperatorType op_type, bool setop_all,
                     TenzzaSetOpKind &out_kind) {
    switch (op_type) {
    case LogicalOperatorType::LOGICAL_UNION:
        out_kind = setop_all ? TENZZA_SETOP_UNION_ALL : TENZZA_SETOP_UNION;
        return true;
    case LogicalOperatorType::LOGICAL_INTERSECT:
        out_kind = setop_all ? TENZZA_SETOP_INTERSECT_ALL : TENZZA_SETOP_INTERSECT;
        return true;
    case LogicalOperatorType::LOGICAL_EXCEPT:
        out_kind = setop_all ? TENZZA_SETOP_EXCEPT_ALL : TENZZA_SETOP_EXCEPT;
        return true;
    default:
        return false;
    }
}

// ============================================================================
// Per-Family Extended Analytical Operator Lowering
// ============================================================================

bool LowerDelimOperator(const LogicalOperator &op, ExtendedAnalyticalOpDesc &out_desc) {
    out_desc = ExtendedAnalyticalOpDesc();
    out_desc.family = ExtendedAnalyticalOpFamily::DELIM_JOIN;
    out_desc.fragment_op_kind = FragmentOpKind::DELIM_JOIN;
    out_desc.op_class = LogicalOpClass::HASH_JOIN;

    if (op.type == LogicalOperatorType::LOGICAL_DELIM_GET) {
        const auto &dget = op.Cast<LogicalDelimGet>();
        out_desc.recognized = true;
        out_desc.delim.role = DelimOpRole::DELIM_GET;
        out_desc.delim.table_index = dget.table_index;
        out_desc.delim.delim_get_count = 1;
        out_desc.delim.delim_get_table_indices.push_back(dget.table_index);
        out_desc.delim.delim_column_types.assign(dget.chunk_types.begin(),
                                                 dget.chunk_types.end());
        out_desc.delim.num_delim_columns = static_cast<uint32_t>(dget.chunk_types.size());
        out_desc.op_summary = "DELIM_SCAN";
        out_desc.selected_variant = JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE);

        std::string bad_col;
        if (CheckTypesForNonBinaryCollation(dget.chunk_types, bad_col)) {
            out_desc.ok = false;
            out_desc.requires_binary_collation = true;
            out_desc.delim.collation_is_non_binary = true;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message =
                "non-binary VARCHAR collation on DELIM_SCAN column: " + bad_col;
            return true;
        }
        out_desc.ok = true;
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    if (op.type == LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
        const auto &dummy = op.Cast<LogicalDummyScan>();
        out_desc.recognized = true;
        out_desc.ok = true;
        out_desc.delim.role = DelimOpRole::DUMMY_SCAN;
        out_desc.delim.table_index = dummy.table_index;
        out_desc.delim.dummy_scan_count = 1;
        out_desc.op_summary = "DUMMY_SCAN";
        out_desc.selected_variant = "scan.filtered";
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    if (op.type != LogicalOperatorType::LOGICAL_DELIM_JOIN &&
        op.type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
        return false;
    }

    const auto &join = op.Cast<LogicalComparisonJoin>();
    out_desc.recognized = true;
    out_desc.delim.is_right_delim = join.delim_flipped;
    if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN) {
        out_desc.delim.role = DelimOpRole::DEPENDENT_JOIN;
        out_desc.op_summary = "DEPENDENT_JOIN";
    } else {
        out_desc.delim.role =
            join.delim_flipped ? DelimOpRole::RIGHT_DELIM_JOIN : DelimOpRole::LEFT_DELIM_JOIN;
        out_desc.op_summary = join.delim_flipped ? "RIGHT_DELIM_JOIN" : "DELIM_JOIN";
    }

    TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
    bool flipped = false;
    if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped)) {
        out_desc.ok = false;
        out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
        out_desc.error_message = "unsupported join type in DELIM_JOIN";
        return true;
    }
    out_desc.delim.join_kind = jkind;
    out_desc.delim.flipped_sides = flipped;

    if (!SupportsJoinConditions(join)) {
        out_desc.ok = false;
        out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        out_desc.error_message = "Unsupported DELIM_JOIN predicate or key descriptor count";
        return true;
    }

    std::string bad_col;
    for (size_t i = 0; i < join.duplicate_eliminated_columns.size(); ++i) {
        if (join.duplicate_eliminated_columns[i]) {
            out_desc.delim.delim_column_types.push_back(
                join.duplicate_eliminated_columns[i]->return_type);
            if (HasNonBinaryVarcharCollationInExpr(*join.duplicate_eliminated_columns[i],
                                                   bad_col)) {
                out_desc.ok = false;
                out_desc.requires_binary_collation = true;
                out_desc.delim.collation_is_non_binary = true;
                out_desc.native_status =
                    static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message =
                    "non-binary VARCHAR collation on DELIM_JOIN duplicate-eliminated key: " +
                    bad_col;
                return true;
            }
        }
    }
    out_desc.delim.num_delim_columns =
        static_cast<uint32_t>(join.duplicate_eliminated_columns.size());
    out_desc.delim.num_conditions = static_cast<uint32_t>(join.conditions.size());

    uint32_t equi_count = 0;
    uint32_t ndf_mask = 0;
    bool has_non_equi = false;
    out_desc.delim.key_specs.reserve(join.conditions.size());
    for (size_t i = 0; i < join.conditions.size(); ++i) {
        const JoinCondition &cond = join.conditions[i];
        if ((cond.left && HasNonBinaryVarcharCollationInExpr(*cond.left, bad_col)) ||
            (cond.right && HasNonBinaryVarcharCollationInExpr(*cond.right, bad_col))) {
            out_desc.ok = false;
            out_desc.requires_binary_collation = true;
            out_desc.delim.collation_is_non_binary = true;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message =
                "non-binary VARCHAR collation on DELIM_JOIN key: " + bad_col;
            return true;
        }
        TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf)) {
            out_desc.ok = false;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message = "unsupported comparison operator in DELIM_JOIN";
            return true;
        }
        TenzzaJoinKeySpec kspec;
        std::memset(&kspec, 0, sizeof(kspec));
        uint32_t lhs_idx = 0;
        uint32_t rhs_idx = 0;
        const bool lhs_direct = cond.left && ExtractColumnIndexFromExpr(*cond.left, lhs_idx);
        const bool rhs_direct = cond.right && ExtractColumnIndexFromExpr(*cond.right, rhs_idx);
        kspec.probe_col_idx = flipped ? rhs_idx : lhs_idx;
        kspec.build_col_idx = flipped ? lhs_idx : rhs_idx;
        kspec.is_not_distinct_from = is_ndf ? 1u : 0u;
        kspec.collation_is_non_binary = 0u;
        kspec.cmp_op = static_cast<uint8_t>(rop);
        kspec.has_expr_key = (lhs_direct && rhs_direct) ? 0u : 1u;
        out_desc.delim.key_specs.push_back(kspec);

        if (is_ndf) ndf_mask |= JoinNullSafeBit(i);
        if (rop == TENZZA_JOIN_CMP_EQ) {
            ++equi_count;
        } else {
            has_non_equi = true;
        }
    }

    if (join.predicate) {
        if (HasNonBinaryVarcharCollationInExpr(*join.predicate, bad_col)) {
            out_desc.ok = false;
            out_desc.requires_binary_collation = true;
            out_desc.delim.collation_is_non_binary = true;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message =
                "non-binary VARCHAR collation on DELIM_JOIN predicate: " + bad_col;
            return true;
        }
        out_desc.delim.has_residual_predicate = true;
        ExprLoweringOptions residual_opts;
        residual_opts.site = ExprLoweringSite::JOIN_RESIDUAL;
        out_desc.delim.residual_program =
            ExprProgramLowerer::LowerJoinResidual(join, residual_opts);
    } else if (has_non_equi) {
        out_desc.delim.has_residual_predicate = true;
    }

    out_desc.delim.num_equi_conditions = equi_count;
    out_desc.delim.is_not_distinct_from_mask = ndf_mask;

    // Inspect correlated subtree for DELIM_GET and DUMMY_SCAN nodes.
    if (join.children.size() == 2) {
        const LogicalOperator *correlated_side =
            join.delim_flipped ? join.children[0].get() : join.children[1].get();
        if (correlated_side) {
            CollectDelimSubtreeNodes(*correlated_side, out_desc.delim.delim_get_count,
                                     out_desc.delim.dummy_scan_count,
                                     out_desc.delim.delim_get_table_indices);
        }
    }

    const uint64_t lhs_est =
        join.children.size() > 0 ? ReadEstimatedCardinality(join.children[0].get()) : 0ULL;
    const uint64_t rhs_est =
        join.children.size() > 1 ? ReadEstimatedCardinality(join.children[1].get()) : 0ULL;
    const uint64_t build_est = flipped ? lhs_est : rhs_est;

    out_desc.delim.recommended_variant =
        (equi_count == 0) ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ
                          : RecommendEquiJoinVariant(jkind, build_est, join.conditions.size(), has_non_equi);
    out_desc.selected_variant = JoinVariantToRegistryId(out_desc.delim.recommended_variant);
    out_desc.ok = true;
    out_desc.support_code = TenzzaSupportCode::SUPPORTED;
    return true;
}

bool LowerCteOperator(const LogicalOperator &op, ExtendedAnalyticalOpDesc &out_desc) {
    out_desc = ExtendedAnalyticalOpDesc();
    out_desc.family = ExtendedAnalyticalOpFamily::CTE;
    out_desc.fragment_op_kind = FragmentOpKind::CTE_REF;
    out_desc.op_class = LogicalOpClass::SCAN_FILTER;

    if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
        const auto &ref = op.Cast<LogicalCTERef>();
        out_desc.recognized = true;
        out_desc.cte.role = CteOpRole::CTE_SCAN_REF;
        out_desc.cte.table_index = ref.table_index;
        out_desc.cte.cte_index = ref.cte_index;
        out_desc.cte.column_count = ref.chunk_types.size();
        out_desc.cte.correlated_column_count = ref.correlated_columns;
        out_desc.cte.is_materialized =
            (ref.materialized_cte != CTEMaterialize::CTE_MATERIALIZE_NEVER);
        out_desc.cte.is_recurring = ref.is_recurring;
        out_desc.cte.schema_types.assign(ref.chunk_types.begin(), ref.chunk_types.end());

        std::string bad_col;
        if (CheckTypesForNonBinaryCollation(ref.chunk_types, bad_col)) {
            out_desc.requires_binary_collation = true;
            out_desc.cte.collation_is_non_binary = true;
        }
        out_desc.op_summary = "CTE_REF";
        out_desc.selected_variant = "scan.filtered";
        out_desc.ok = true;
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    if (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE ||
        op.type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) {
        const auto &cte = op.Cast<LogicalCTE>();
        out_desc.recognized = true;
        out_desc.cte.role = (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE)
                                ? CteOpRole::MATERIALIZED_CTE
                                : CteOpRole::RECURSIVE_CTE;
        out_desc.cte.cte_name = cte.ctename;
        out_desc.cte.table_index = cte.table_index;
        out_desc.cte.cte_index = cte.table_index;
        out_desc.cte.column_count = cte.column_count;
        out_desc.cte.correlated_column_count = cte.correlated_columns.size();
        out_desc.cte.is_materialized =
            (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
        if (cte.children.size() >= 1 && cte.children[0]) {
            out_desc.cte.schema_types.assign(cte.children[0]->types.begin(),
                                             cte.children[0]->types.end());
            std::string bad_col;
            if (CheckTypesForNonBinaryCollation(cte.children[0]->types, bad_col)) {
                out_desc.requires_binary_collation = true;
                out_desc.cte.collation_is_non_binary = true;
            }
        }
        if (cte.children.size() >= 2 && cte.children[1]) {
            out_desc.cte.ref_count_in_consumer =
                CountMatchingCteRefs(*cte.children[1], cte.table_index);
        }
        out_desc.op_summary =
            (op.type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE)
                ? "MATERIALIZED_CTE"
                : "RECURSIVE_CTE";
        out_desc.selected_variant = "scan.filtered";
        out_desc.ok = true;
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    return false;
}

bool LowerJoinOrNestedLoopOperator(const LogicalOperator &op,
                                   ExtendedAnalyticalOpDesc &out_desc) {
    out_desc = ExtendedAnalyticalOpDesc();
    out_desc.family = ExtendedAnalyticalOpFamily::JOIN_OR_NLJ;
    out_desc.op_class = LogicalOpClass::HASH_JOIN;

    if (op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
        op.type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN) {
        out_desc.recognized = true;
        out_desc.ok = true;
        out_desc.fragment_op_kind = FragmentOpKind::NESTED_LOOP_JOIN;
        out_desc.join.resolved_op_kind = FragmentOpKind::NESTED_LOOP_JOIN;
        out_desc.join.join_kind = TENZZA_JOIN_INNER;
        out_desc.join.is_cross_product =
            (op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
        out_desc.join.recommended_variant = TENZZA_JOIN_VARIANT_J5_RANGE_NLJ;
        out_desc.join.plan_desc.join_kind = static_cast<int32_t>(TENZZA_JOIN_INNER);
        out_desc.join.plan_desc.variant_hint =
            static_cast<int32_t>(TENZZA_JOIN_VARIANT_J5_RANGE_NLJ);
        out_desc.join.plan_desc.skew_chain_threshold = 64u;
        out_desc.join.SyncPointers();
        out_desc.op_summary = out_desc.join.is_cross_product
                                  ? "NESTED_LOOP_JOIN(CROSS_PRODUCT)"
                                  : "NESTED_LOOP_JOIN(POSITIONAL)";
        out_desc.selected_variant = JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J5_RANGE_NLJ);
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    if (op.type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
        const auto &aj = op.Cast<LogicalAnyJoin>();
        out_desc.recognized = true;
        out_desc.fragment_op_kind = FragmentOpKind::NESTED_LOOP_JOIN;
        out_desc.join.resolved_op_kind = FragmentOpKind::NESTED_LOOP_JOIN;
        out_desc.join.is_any_join = true;

        TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(aj.join_type, jkind, flipped)) {
            out_desc.ok = false;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
            out_desc.error_message = "unsupported join type in LOGICAL_ANY_JOIN";
            return true;
        }
        out_desc.join.join_kind = jkind;
        out_desc.join.flipped_sides = flipped;
        out_desc.join.is_single_join = (aj.join_type == JoinType::SINGLE);
        out_desc.join.recommended_variant = TENZZA_JOIN_VARIANT_J5_RANGE_NLJ;

        if (aj.condition) {
            std::string bad_col;
            if (HasNonBinaryVarcharCollationInExpr(*aj.condition, bad_col)) {
                out_desc.ok = false;
                out_desc.requires_binary_collation = true;
                out_desc.join.collation_is_non_binary = true;
                out_desc.native_status =
                    static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message =
                    "non-binary VARCHAR collation in LOGICAL_ANY_JOIN condition: " + bad_col;
                return true;
            }
            out_desc.join.has_residual_expr = true;
            ExprLoweringOptions expr_opts;
            expr_opts.site = ExprLoweringSite::JOIN_RESIDUAL;
            out_desc.join.residual_program =
                ExprProgramLowerer::LowerAnyJoinCondition(aj, expr_opts);
        }

        out_desc.join.plan_desc.join_kind = static_cast<int32_t>(jkind);
        out_desc.join.plan_desc.variant_hint =
            static_cast<int32_t>(TENZZA_JOIN_VARIANT_J5_RANGE_NLJ);
        out_desc.join.plan_desc.skew_chain_threshold = 64u;
        out_desc.join.SyncPointers();
        out_desc.op_summary = "NESTED_LOOP_JOIN(ANY:" + JoinTypeToString(aj.join_type) + ")";
        out_desc.selected_variant = JoinVariantToRegistryId(TENZZA_JOIN_VARIANT_J5_RANGE_NLJ);
        out_desc.ok = true;
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    if (op.type == LogicalOperatorType::LOGICAL_ASOF_JOIN) {
        const auto &join = static_cast<const LogicalComparisonJoin &>(op);
        out_desc.recognized = true;
        out_desc.join.is_asof_join = true;
        TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
        bool flipped = false;
        if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped) || flipped ||
            (jkind != TENZZA_JOIN_INNER && jkind != TENZZA_JOIN_LEFT &&
             jkind != TENZZA_JOIN_RIGHT && jkind != TENZZA_JOIN_FULL &&
             jkind != TENZZA_JOIN_SEMI && jkind != TENZZA_JOIN_ANTI)) {
            out_desc.ok = false;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
            out_desc.error_message = "unsupported join type in LOGICAL_ASOF_JOIN";
            return true;
        }
        if (join.predicate != nullptr) {
            std::string pred_bad_col;
            if (HasNonBinaryVarcharCollationInExpr(*join.predicate, pred_bad_col)) {
                out_desc.ok = false;
                out_desc.requires_binary_collation = true;
                out_desc.join.collation_is_non_binary = true;
                out_desc.native_status =
                    static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message =
                    "non-binary VARCHAR collation on ASOF JOIN residual predicate: " + pred_bad_col;
                return true;
            }
            if (jkind != TENZZA_JOIN_INNER && jkind != TENZZA_JOIN_LEFT &&
                jkind != TENZZA_JOIN_RIGHT && jkind != TENZZA_JOIN_FULL) {
                out_desc.ok = false;
                out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message =
                    "residual predicate on SEMI/ANTI LOGICAL_ASOF_JOIN is unsupported";
                return true;
            }
            out_desc.join.has_residual_expr = true;
        }
        std::string bad_col;
        uint32_t equi_cnt = 0u, asof_cnt = 0u;
        for (size_t i = 0u; i < join.conditions.size(); ++i) {
            const JoinCondition &cond = join.conditions[i];
            if ((cond.left && HasNonBinaryVarcharCollationInExpr(*cond.left, bad_col)) ||
                (cond.right && HasNonBinaryVarcharCollationInExpr(*cond.right, bad_col))) {
                out_desc.ok = false;
                out_desc.requires_binary_collation = true;
                out_desc.join.collation_is_non_binary = true;
                out_desc.native_status =
                    static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message =
                    "non-binary VARCHAR collation on ASOF JOIN key: " + bad_col;
                return true;
            }
            TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
            bool is_ndf = false;
            if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf)) {
                out_desc.ok = false;
                out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message = "unsupported comparison in LOGICAL_ASOF_JOIN";
                return true;
            }
            if (rop == TENZZA_JOIN_CMP_EQ) {
                ++equi_cnt;
            } else if (rop == TENZZA_JOIN_CMP_LT || rop == TENZZA_JOIN_CMP_LE ||
                       rop == TENZZA_JOIN_CMP_GT || rop == TENZZA_JOIN_CMP_GE) {
                ++asof_cnt;
            } else {
                out_desc.ok = false;
                out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
                out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
                out_desc.error_message = "unsupported inequality in LOGICAL_ASOF_JOIN";
                return true;
            }
        }
        if (asof_cnt != 1u || equi_cnt > 15u) {
            out_desc.ok = false;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message = "ASOF JOIN requires 1 inequality and 0..15 equality keys";
            return true;
        }
        out_desc.join.join_kind = jkind;
        out_desc.join.resolved_op_kind = FragmentOpKind::HASH_JOIN;
        out_desc.fragment_op_kind = FragmentOpKind::HASH_JOIN;
        out_desc.join.recommended_variant = TENZZA_JOIN_VARIANT_J8_ASOF;
        out_desc.join.plan_desc.join_kind = static_cast<int32_t>(jkind);
        out_desc.join.plan_desc.variant_hint = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J8_ASOF);
        out_desc.op_summary = "ASOF_JOIN(" + JoinTypeToString(join.join_type) + ")";
        out_desc.selected_variant = "join.j8_asof";
        out_desc.ok = true;
        out_desc.support_code = TenzzaSupportCode::SUPPORTED;
        return true;
    }

    if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return false;
    }

    const auto &join = op.Cast<LogicalComparisonJoin>();
    out_desc.recognized = true;

    TenzzaJoinKind jkind = TENZZA_JOIN_INNER;
    bool flipped = false;
    if (!TryMapDuckDbJoinType(join.join_type, jkind, flipped)) {
        out_desc.ok = false;
        out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
        out_desc.error_message = "unsupported join type in LOGICAL_COMPARISON_JOIN";
        return true;
    }
    out_desc.join.join_kind = jkind;
    out_desc.join.flipped_sides = flipped;
    out_desc.join.is_single_join = (join.join_type == JoinType::SINGLE);

    if (!SupportsJoinConditions(join)) {
        out_desc.ok = false;
        out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        out_desc.error_message = "Unsupported comparison join predicate or key descriptor count";
        return true;
    }

    std::string bad_col;
    uint32_t equi_count = 0;
    uint32_t ndf_mask = 0;
    bool has_non_equi = false;
    out_desc.join.key_specs.reserve(join.conditions.size());

    for (size_t i = 0; i < join.conditions.size(); ++i) {
        const JoinCondition &cond = join.conditions[i];
        if ((cond.left && HasNonBinaryVarcharCollationInExpr(*cond.left, bad_col)) ||
            (cond.right && HasNonBinaryVarcharCollationInExpr(*cond.right, bad_col))) {
            out_desc.ok = false;
            out_desc.requires_binary_collation = true;
            out_desc.join.collation_is_non_binary = true;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message =
                "non-binary VARCHAR collation on join key: " + bad_col;
            return true;
        }
        TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ;
        bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf)) {
            out_desc.ok = false;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_UNSUPPORTED);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message = "unsupported join condition comparison type";
            return true;
        }

        TenzzaJoinKeySpec kspec;
        std::memset(&kspec, 0, sizeof(kspec));
        uint32_t lhs_idx = 0;
        uint32_t rhs_idx = 0;
        const bool lhs_direct = cond.left && ExtractColumnIndexFromExpr(*cond.left, lhs_idx);
        const bool rhs_direct = cond.right && ExtractColumnIndexFromExpr(*cond.right, rhs_idx);
        kspec.probe_col_idx = flipped ? rhs_idx : lhs_idx;
        kspec.build_col_idx = flipped ? lhs_idx : rhs_idx;
        kspec.is_not_distinct_from = is_ndf ? 1u : 0u;
        kspec.collation_is_non_binary = 0u;
        kspec.cmp_op = static_cast<uint8_t>(rop);
        kspec.has_expr_key = (lhs_direct && rhs_direct) ? 0u : 1u;
        out_desc.join.key_specs.push_back(kspec);

        if (is_ndf) ndf_mask |= JoinNullSafeBit(i);
        if (rop == TENZZA_JOIN_CMP_EQ) {
            ++equi_count;
        } else {
            has_non_equi = true;
        }
    }

    if (join.predicate) {
        if (HasNonBinaryVarcharCollationInExpr(*join.predicate, bad_col)) {
            out_desc.ok = false;
            out_desc.requires_binary_collation = true;
            out_desc.join.collation_is_non_binary = true;
            out_desc.native_status = static_cast<int32_t>(TENZZA_JOIN_ERR_NON_BINARY_COLLATION);
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.error_message =
                "non-binary VARCHAR collation on join residual predicate: " + bad_col;
            return true;
        }
        out_desc.join.has_residual_expr = true;
        ExprLoweringOptions expr_opts;
        expr_opts.site = ExprLoweringSite::JOIN_RESIDUAL;
        out_desc.join.residual_program =
            ExprProgramLowerer::LowerJoinResidual(join, expr_opts);
    } else if (has_non_equi) {
        out_desc.join.has_residual_expr = true;
    }

    const bool range_or_nlj = (equi_count == 0);
    out_desc.join.is_range_only = range_or_nlj;
    out_desc.join.resolved_op_kind =
        range_or_nlj ? FragmentOpKind::NESTED_LOOP_JOIN : FragmentOpKind::HASH_JOIN;
    out_desc.fragment_op_kind = out_desc.join.resolved_op_kind;

    const uint64_t lhs_est =
        join.children.size() > 0 ? ReadEstimatedCardinality(join.children[0].get()) : 0ULL;
    const uint64_t rhs_est =
        join.children.size() > 1 ? ReadEstimatedCardinality(join.children[1].get()) : 0ULL;
    const uint64_t build_est = flipped ? lhs_est : rhs_est;

    out_desc.join.recommended_variant =
        range_or_nlj ? TENZZA_JOIN_VARIANT_J5_RANGE_NLJ
                     : RecommendEquiJoinVariant(jkind, build_est, join.conditions.size(), has_non_equi);

    out_desc.join.plan_desc.join_kind = static_cast<int32_t>(jkind);
    out_desc.join.plan_desc.variant_hint =
        static_cast<int32_t>(out_desc.join.recommended_variant);
    out_desc.join.plan_desc.is_not_distinct_from_mask = ndf_mask;
    out_desc.join.plan_desc.skew_chain_threshold = 64u;
    out_desc.join.SyncPointers();

    if (range_or_nlj) {
        out_desc.op_summary =
            "NESTED_LOOP_JOIN(" + JoinTypeToString(join.join_type) + ")";
    } else {
        out_desc.op_summary = "HASH_JOIN(" + JoinTypeToString(join.join_type) + ")";
    }
    out_desc.selected_variant = JoinVariantToRegistryId(out_desc.join.recommended_variant);
    out_desc.ok = true;
    out_desc.support_code = TenzzaSupportCode::SUPPORTED;
    return true;
}

bool LowerColumnDataScanOperator(const LogicalOperator &op,
                                 ExtendedAnalyticalOpDesc &out_desc) {
    if (op.type != LogicalOperatorType::LOGICAL_CHUNK_GET) {
        return false;
    }
    const auto &chunk_get = op.Cast<LogicalColumnDataGet>();
    out_desc = ExtendedAnalyticalOpDesc();
    out_desc.recognized = true;
    out_desc.family = ExtendedAnalyticalOpFamily::COLUMN_DATA_SCAN;
    out_desc.fragment_op_kind = FragmentOpKind::SCAN;
    out_desc.op_class = LogicalOpClass::SCAN_FILTER;

    out_desc.column_data_scan.table_index = chunk_get.table_index;
    out_desc.column_data_scan.column_count =
        static_cast<uint32_t>(chunk_get.chunk_types.size());
    out_desc.column_data_scan.has_materialized_collection =
        static_cast<bool>(chunk_get.collection);
    if (chunk_get.collection) {
        out_desc.column_data_scan.row_count =
            static_cast<uint64_t>(chunk_get.collection->Count());
        out_desc.column_data_scan.chunk_count =
            static_cast<uint64_t>(chunk_get.collection->ChunkCount());
    }

    out_desc.column_data_scan.column_types.assign(chunk_get.chunk_types.begin(),
                                                  chunk_get.chunk_types.end());
    out_desc.column_data_scan.tenzza_dtypes.reserve(chunk_get.chunk_types.size());
    out_desc.column_data_scan.all_types_compatible = true;

    std::string bad_col;
    for (size_t i = 0; i < chunk_get.chunk_types.size(); ++i) {
        if (HasNonBinaryVarcharCollationInType(chunk_get.chunk_types[i], bad_col)) {
            out_desc.requires_binary_collation = true;
            out_desc.column_data_scan.collation_is_non_binary = true;
        }
        TenzzaDType dtype = TENZZA_DTYPE_I64;
        uint8_t dec_w = 0;
        uint8_t dec_s = 0;
        if (ExprProgramLowerer::TryMapLogicalTypeToDType(chunk_get.chunk_types[i], dtype,
                                                            dec_w, dec_s)) {
            out_desc.column_data_scan.tenzza_dtypes.push_back(dtype);
        } else {
            out_desc.column_data_scan.all_types_compatible = false;
            out_desc.column_data_scan.tenzza_dtypes.push_back(TENZZA_DTYPE_I64);
        }
    }

    std::ostringstream oss;
    oss << "COLUMN_DATA_SCAN(rows=" << out_desc.column_data_scan.row_count
        << ",cols=" << out_desc.column_data_scan.column_count << ")";
    out_desc.op_summary = oss.str();
    out_desc.selected_variant = "scan.filtered";
    out_desc.ok = true;
    out_desc.support_code = TenzzaSupportCode::SUPPORTED;
    return true;
}

bool LowerWindowOperator(const LogicalWindow &op, ExtendedAnalyticalOpDesc &out_desc) {
    out_desc = ExtendedAnalyticalOpDesc();
    out_desc.recognized = true;
    out_desc.family = ExtendedAnalyticalOpFamily::WINDOW;
    out_desc.fragment_op_kind = FragmentOpKind::WINDOW;
    out_desc.op_class = LogicalOpClass::WINDOW;
    out_desc.window.window_index = op.window_index;
    out_desc.selected_variant = "window.native_gpu";
    out_desc.op_summary = "WINDOW(" + std::to_string(op.expressions.size()) + ")";

    if (op.expressions.empty()) {
        out_desc.ok = false;
        out_desc.window.all_frames_supported = false;
        out_desc.window.window_status = static_cast<int32_t>(TENZZA_WIN_ERR_INVALID_ARG);
        out_desc.native_status = out_desc.window.window_status;
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        out_desc.window.fail_reason = "LogicalWindow has zero window expressions";
        out_desc.error_message = out_desc.window.fail_reason;
        return true;
    }

    out_desc.window.window_specs.reserve(op.expressions.size());
    out_desc.window.frame_kinds.reserve(op.expressions.size());
    out_desc.window.bounded_frame_specs.reserve(op.expressions.size());
    out_desc.window.has_bounded_frames.reserve(op.expressions.size());
    out_desc.window.ext_frame_specs.reserve(op.expressions.size());
    out_desc.window.has_ext_frames.reserve(op.expressions.size());
    out_desc.window.all_frames_supported = true;

    for (size_t i = 0; i < op.expressions.size(); ++i) {
        if (!op.expressions[i] ||
            op.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) {
            out_desc.ok = false;
            out_desc.window.all_frames_supported = false;
            out_desc.window.window_status =
                static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_OP);
            out_desc.native_status = out_desc.window.window_status;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.window.fail_reason = "non-window expression inside LogicalWindow";
            out_desc.error_message = out_desc.window.fail_reason;
            return true;
        }

        const auto &wexpr = op.expressions[i]->Cast<BoundWindowExpression>();
        TenzzaWindowSpec spec;
        std::memset(&spec, 0, sizeof(spec));
        TenzzaWindowBoundedFrameSpec bounded_spec;
        std::memset(&bounded_spec, 0, sizeof(bounded_spec));
        spec.has_exclude_clause =
            (wexpr.exclude_clause != WindowExcludeMode::NO_OTHER) ? 1u : 0u;
        spec.ignore_nulls = wexpr.ignore_nulls ? 1u : 0u;
        spec.has_filter_clause = (wexpr.filter_expr != nullptr) ? 1u : 0u;

        // 1. Mandatory binary collation check across partitions, orders, children, and output.
        std::string bad_col;
        bool non_binary = HasNonBinaryVarcharCollationInType(wexpr.return_type, bad_col);
        for (size_t p = 0; !non_binary && p < wexpr.partitions.size(); ++p) {
            if (wexpr.partitions[p] &&
                HasNonBinaryVarcharCollationInExpr(*wexpr.partitions[p], bad_col)) {
                non_binary = true;
            }
        }
        for (size_t o = 0; !non_binary && o < wexpr.orders.size(); ++o) {
            if (wexpr.orders[o].expression &&
                HasNonBinaryVarcharCollationInExpr(*wexpr.orders[o].expression, bad_col)) {
                non_binary = true;
            }
        }
        for (size_t c = 0; !non_binary && c < wexpr.children.size(); ++c) {
            if (wexpr.children[c] &&
                HasNonBinaryVarcharCollationInExpr(*wexpr.children[c], bad_col)) {
                non_binary = true;
            }
        }
        if (!non_binary && wexpr.filter_expr &&
            HasNonBinaryVarcharCollationInExpr(*wexpr.filter_expr, bad_col)) {
            non_binary = true;
        }
        if (non_binary) {
            spec.collation_is_non_binary = 1u;
            spec.frame_kind = static_cast<int32_t>(TENZZA_WIN_FRAME_UNSUPPORTED);
            out_desc.window.window_specs.push_back(spec);
            out_desc.window.frame_kinds.push_back(TENZZA_WIN_FRAME_UNSUPPORTED);
            out_desc.window.bounded_frame_specs.push_back(bounded_spec);
            out_desc.window.has_bounded_frames.push_back(0u);
            out_desc.ok = false;
            out_desc.requires_binary_collation = true;
            out_desc.window.collation_is_non_binary = true;
            out_desc.window.all_frames_supported = false;
            out_desc.window.window_status =
                static_cast<int32_t>(TENZZA_WIN_ERR_NON_BINARY_COLLATION);
            out_desc.native_status = out_desc.window.window_status;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.window.fail_reason =
                "non-binary VARCHAR collation in LogicalWindow: " + bad_col;
            out_desc.error_message = out_desc.window.fail_reason;
            return true;
        }

        // 2. Explicit frame & clause classification (including M4 general bounded RANGE,
        //    GROUPS, EXCLUDE {CURRENT ROW, GROUP, TIES}, IGNORE NULLS, and Window FILTER).
        std::string frame_fail;
        bool has_bounded = false;
        bool has_ext = false;
        TenzzaWindowExtFrameSpec ext_spec;
        std::memset(&ext_spec, 0, sizeof(ext_spec));
        TenzzaWindowFrameKind frame_kind = TENZZA_WIN_FRAME_UNSUPPORTED;
        const bool whole_part_grouped = IsWholePartitionAggViaGroupedExec(wexpr, frame_fail);
        const bool framed_gpu_ext =
            !whole_part_grouped && ShouldExecuteViaFramedWindowOnGpu(wexpr, frame_fail);
        if (whole_part_grouped || framed_gpu_ext) {
            frame_kind = TENZZA_WIN_FRAME_FULL_PARTITION;
        } else if (NeedsM4GeneralWindow(wexpr)) {
            if (ClassifyM4GeneralWindowFrame(wexpr, frame_kind, ext_spec, frame_fail)) {
                has_ext = true;
                out_desc.selected_variant = "window.general_t1";
            } else {
                frame_kind = TENZZA_WIN_FRAME_UNSUPPORTED;
            }
        } else {
            frame_kind = ClassifyWindowFrame(wexpr, bounded_spec, has_bounded, frame_fail);
        }
        spec.frame_kind = static_cast<int32_t>(frame_kind);
        if (frame_kind == TENZZA_WIN_FRAME_UNSUPPORTED) {
            out_desc.window.window_specs.push_back(spec);
            out_desc.window.frame_kinds.push_back(TENZZA_WIN_FRAME_UNSUPPORTED);
            out_desc.window.bounded_frame_specs.push_back(bounded_spec);
            out_desc.window.has_bounded_frames.push_back(0u);
            out_desc.window.ext_frame_specs.push_back(ext_spec);
            out_desc.window.has_ext_frames.push_back(0u);
            out_desc.ok = false;
            out_desc.window.all_frames_supported = false;
            out_desc.window.window_status =
                static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_FRAME);
            out_desc.native_status = out_desc.window.window_status;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.window.fail_reason = frame_fail;
            out_desc.error_message = frame_fail;
            return true;
        }

        // 3. Map window function kind.
        TenzzaWindowFunc func_kind = TENZZA_WIN_ROW_NUMBER;
        std::string func_fail;
        if (!TryMapWindowFunctionKind(wexpr, func_kind, func_fail)) {
            out_desc.window.window_specs.push_back(spec);
            out_desc.window.frame_kinds.push_back(frame_kind);
            out_desc.window.bounded_frame_specs.push_back(bounded_spec);
            out_desc.window.has_bounded_frames.push_back(has_bounded ? 1u : 0u);
            out_desc.window.ext_frame_specs.push_back(ext_spec);
            out_desc.window.has_ext_frames.push_back(has_ext ? 1u : 0u);
            out_desc.ok = false;
            out_desc.window.all_frames_supported = false;
            out_desc.window.window_status =
                static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_OP);
            out_desc.native_status = out_desc.window.window_status;
            out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
            out_desc.window.fail_reason = func_fail;
            out_desc.error_message = func_fail;
            return true;
        }
        spec.func_kind = static_cast<int32_t>(func_kind);

        // Over-width tuples are projected to non-null dense ranks at execution.
        // Describe that work table, never the unbounded logical tuple in a C array.
        const CompositeKeyLayout parts(wexpr.partitions.size()), ordering(wexpr.orders.size());
        const bool projected = parts.Size() != wexpr.partitions.size() || ordering.Size() != wexpr.orders.size();
        spec.num_partition_keys = static_cast<uint32_t>(parts.Size());
        for (uint32_t p = 0; p < spec.num_partition_keys; ++p) {
            uint32_t col_idx = projected ? p : 0u;
            if (!projected && wexpr.partitions[p]) {
                (void)ExtractColumnIndexFromExpr(*wexpr.partitions[p], col_idx);
            }
            spec.partition_col_idxs[p] = col_idx;
        }

        spec.num_order_keys = static_cast<uint32_t>(ordering.Size());
        for (uint32_t o = 0; o < spec.num_order_keys; ++o) {
            uint32_t col_idx = projected ? spec.num_partition_keys + o : 0u;
            if (!projected && wexpr.orders[o].expression) {
                (void)ExtractColumnIndexFromExpr(*wexpr.orders[o].expression, col_idx);
            }
            spec.order_col_idxs[o] = col_idx;
            spec.order_flags[o] = ordering.Flags(o, EncodeOrderFlags(wexpr.orders[ordering.Begin(o)]));
        }

        if (func_kind == TENZZA_WIN_NTH_ROW_ID) {
            spec.value_col_idx = spec.num_partition_keys + spec.num_order_keys;
        } else if (!wexpr.children.empty() && wexpr.children[0]) {
            uint32_t val_col = 0;
            if (projected) {
                spec.value_col_idx = spec.num_partition_keys + spec.num_order_keys;
            } else if (ExtractColumnIndexFromExpr(*wexpr.children[0], val_col)) {
                spec.value_col_idx = val_col;
            }
        }

        if (func_kind == TENZZA_WIN_LAG || func_kind == TENZZA_WIN_LEAD) {
            spec.lag_lead_offset = 1;
            if (wexpr.offset_expr) {
                int64_t off_val = 1;
                if (TryExtractConstantInt64(*wexpr.offset_expr, off_val)) {
                    spec.lag_lead_offset = off_val;
                } else if (wexpr.offset_expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    spec.func_kind = func_kind == TENZZA_WIN_LAG ? TENZZA_WIN_LAG_ROW_ID : TENZZA_WIN_LEAD_ROW_ID;
                    spec.value_col_idx = spec.num_partition_keys + spec.num_order_keys;
                }
            }
            if (wexpr.default_expr) {
                int64_t def_bits = 0;
                if (TryExtractConstantInt64(*wexpr.default_expr, def_bits)) {
                    spec.has_default_value = 1u;
                    spec.default_i64_or_bits = def_bits;
                }
            }
        }

        out_desc.window.window_specs.push_back(spec);
        out_desc.window.frame_kinds.push_back(frame_kind);
        out_desc.window.bounded_frame_specs.push_back(bounded_spec);
        out_desc.window.has_bounded_frames.push_back(has_bounded ? 1u : 0u);
        out_desc.window.ext_frame_specs.push_back(ext_spec);
        out_desc.window.has_ext_frames.push_back(has_ext ? 1u : 0u);
        if (has_bounded && !out_desc.window.has_bounded_frame) {
            out_desc.window.has_bounded_frame = true;
            out_desc.window.start_kind =
                static_cast<TenzzaWindowBoundKind>(bounded_spec.start_kind);
            out_desc.window.end_kind =
                static_cast<TenzzaWindowBoundKind>(bounded_spec.end_kind);
            out_desc.window.start_offset = bounded_spec.start_offset;
            out_desc.window.end_offset = bounded_spec.end_offset;
        }
    }

    out_desc.ok = true;
    out_desc.window.window_status = static_cast<int32_t>(TENZZA_WIN_OK);
    out_desc.native_status = 0;
    out_desc.support_code = TenzzaSupportCode::SUPPORTED;
    return true;
}

bool LowerSetOperationOperator(const LogicalSetOperation &op,
                               ExtendedAnalyticalOpDesc &out_desc) {
    out_desc = ExtendedAnalyticalOpDesc();
    out_desc.recognized = true;
    out_desc.family = ExtendedAnalyticalOpFamily::SET_OP;
    out_desc.fragment_op_kind = FragmentOpKind::SET_OP;
    out_desc.op_class = LogicalOpClass::SET_OP;
    out_desc.set_op.table_index = op.table_index;
    out_desc.set_op.setop_all = op.setop_all;
    out_desc.set_op.allow_out_of_order = op.allow_out_of_order;
    out_desc.selected_variant = "setop.native_gpu";

    TenzzaSetOpKind skind = TENZZA_SETOP_UNION;
    if (!TryMapSetOpKind(op.type, op.setop_all, skind)) {
        out_desc.ok = false;
        out_desc.set_op.window_status =
            static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_OP);
        out_desc.native_status = out_desc.set_op.window_status;
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_LOGICAL_OPERATOR;
        out_desc.error_message = "unsupported LogicalSetOperation type";
        return true;
    }

    out_desc.set_op.spec.setop_kind = static_cast<int32_t>(skind);
    // A wide comparison tuple becomes one rank in the joint input domain.
    out_desc.set_op.spec.num_cols = op.column_count > TENZZA_WINDOW_MAX_KEYS
                                          ? 1u : static_cast<uint32_t>(op.column_count);
    out_desc.op_summary = SetOpKindToName(skind);

    if (op.column_count == 0) {
        out_desc.ok = false;
        out_desc.set_op.window_status =
            static_cast<int32_t>(TENZZA_WIN_ERR_UNSUPPORTED_OP);
        out_desc.native_status = out_desc.set_op.window_status;
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        out_desc.error_message = "SET_OP needs at least one column";
        return true;
    }

    // Collect output types and validate binary collation across output and both input sides.
    if (!op.types.empty()) {
        out_desc.set_op.output_types.assign(op.types.begin(), op.types.end());
    } else if (!op.children.empty() && op.children[0]) {
        out_desc.set_op.output_types.assign(op.children[0]->types.begin(),
                                            op.children[0]->types.end());
    }

    std::string bad_col;
    bool non_binary = CheckTypesForNonBinaryCollation(op.types, bad_col);
    for (size_t i = 0; !non_binary && i < op.children.size(); ++i) {
        if (op.children[i] &&
            CheckTypesForNonBinaryCollation(op.children[i]->types, bad_col)) {
            non_binary = true;
        }
    }
    if (non_binary) {
        out_desc.ok = false;
        out_desc.requires_binary_collation = true;
        out_desc.set_op.collation_is_non_binary = true;
        out_desc.set_op.spec.collation_is_non_binary = 1u;
        out_desc.set_op.window_status =
            static_cast<int32_t>(TENZZA_WIN_ERR_NON_BINARY_COLLATION);
        out_desc.native_status = out_desc.set_op.window_status;
        out_desc.support_code = TenzzaSupportCode::UNSUPPORTED_EXPRESSION;
        out_desc.error_message =
            "non-binary VARCHAR collation in SET_OP (" + out_desc.op_summary + "): " + bad_col;
        return true;
    }

    out_desc.ok = true;
    out_desc.set_op.window_status = static_cast<int32_t>(TENZZA_WIN_OK);
    out_desc.native_status = 0;
    out_desc.support_code = TenzzaSupportCode::SUPPORTED;
    return true;
}

bool TryLowerExtendedAnalyticalOperator(const LogicalOperator &op,
                                        ExtendedAnalyticalOpDesc &out_desc) {
    switch (op.type) {
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_GET:
    case LogicalOperatorType::LOGICAL_DUMMY_SCAN:
        return LowerDelimOperator(op, out_desc);
    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
    case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
    case LogicalOperatorType::LOGICAL_CTE_REF:
        return LowerCteOperator(op, out_desc);
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_POSITIONAL_JOIN:
        return LowerJoinOrNestedLoopOperator(op, out_desc);
    case LogicalOperatorType::LOGICAL_CHUNK_GET:
        return LowerColumnDataScanOperator(op, out_desc);
    case LogicalOperatorType::LOGICAL_WINDOW:
        return LowerWindowOperator(op.Cast<LogicalWindow>(), out_desc);
    case LogicalOperatorType::LOGICAL_UNION:
    case LogicalOperatorType::LOGICAL_INTERSECT:
    case LogicalOperatorType::LOGICAL_EXCEPT:
        return LowerSetOperationOperator(op.Cast<LogicalSetOperation>(), out_desc);
    default:
        out_desc = ExtendedAnalyticalOpDesc();
        return false;
    }
}

} // namespace tenzza
} // namespace duckdb
