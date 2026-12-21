// SPDX-License-Identifier: Apache-2.0
// Lowering support for extended relational analytical operators into the unified
// Fragment IR and native native GPU C ABI descriptors (strict -std=c++11):
//   - Correlated/delim joins (DELIM_JOIN / right-flipped DELIM_JOIN + DELIM_GET + DUMMY_SCAN)
//   - Materialized / recursive CTE producers and CTE_REF scans
//   - Comparison, arbitrary-condition, and cross-product joins (HASH_JOIN / NESTED_LOOP_JOIN)
//     including INNER/LEFT/RIGHT/FULL/SEMI/ANTI/MARK/SINGLE/RIGHT_SEMI/RIGHT_ANTI
//   - In-memory ColumnDataCollection scans (LOGICAL_CHUNK_GET / COLUMN_DATA_SCAN)
//   - Window operators with strict frame classification and fail-closed clause guards
//   - Bag and distinct set operations (UNION / INTERSECT / EXCEPT [ALL])
#pragma once

#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_ir.hpp"
#include "planner/kernel_registry.hpp"
#include "tenzza_join_api.h"
#include "tenzza_window_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_support.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"
#include "duckdb/planner/operator/logical_window.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

class LogicalFilter;
class LogicalComparisonJoin;

namespace tenzza {

enum class ExtendedAnalyticalOpFamily : uint8_t {
    NONE = 0,
    DELIM_JOIN = 1,
    CTE = 2,
    JOIN_OR_NLJ = 3,
    COLUMN_DATA_SCAN = 4,
    WINDOW = 5,
    SET_OP = 6,
};

enum class DelimOpRole : uint8_t {
    LEFT_DELIM_JOIN = 0,
    RIGHT_DELIM_JOIN = 1,
    DEPENDENT_JOIN = 2,
    DELIM_GET = 3,
    DUMMY_SCAN = 4,
};

enum class CteOpRole : uint8_t {
    MATERIALIZED_CTE = 0,
    RECURSIVE_CTE = 1,
    CTE_SCAN_REF = 2,
};

struct DelimJoinLoweringDesc {
    DelimOpRole role;
    TenzzaJoinKind join_kind;
    bool is_right_delim;
    bool flipped_sides;
    idx_t table_index;
    uint32_t num_delim_columns;
    uint32_t num_conditions;
    uint32_t num_equi_conditions;
    uint32_t is_not_distinct_from_mask;
    bool has_residual_predicate;
    uint32_t delim_get_count;
    uint32_t dummy_scan_count;
    bool collation_is_non_binary;
    TenzzaJoinVariant recommended_variant;
    std::vector<idx_t> delim_get_table_indices;
    std::vector<LogicalType> delim_column_types;
    std::vector<TenzzaJoinKeySpec> key_specs;
    LoweredExprProgram residual_program;

    DelimJoinLoweringDesc()
        : role(DelimOpRole::LEFT_DELIM_JOIN),
          join_kind(TENZZA_JOIN_INNER),
          is_right_delim(false),
          flipped_sides(false),
          table_index(0),
          num_delim_columns(0),
          num_conditions(0),
          num_equi_conditions(0),
          is_not_distinct_from_mask(0),
          has_residual_predicate(false),
          delim_get_count(0),
          dummy_scan_count(0),
          collation_is_non_binary(false),
          recommended_variant(TENZZA_JOIN_VARIANT_AUTO) {}
};

struct CteLoweringDesc {
    CteOpRole role;
    std::string cte_name;
    idx_t table_index;
    idx_t cte_index;
    idx_t column_count;
    idx_t correlated_column_count;
    bool is_materialized;
    bool is_recurring;
    uint32_t ref_count_in_consumer;
    bool collation_is_non_binary;
    std::vector<LogicalType> schema_types;

    CteLoweringDesc()
        : role(CteOpRole::CTE_SCAN_REF),
          table_index(0),
          cte_index(0),
          column_count(0),
          correlated_column_count(0),
          is_materialized(false),
          is_recurring(false),
          ref_count_in_consumer(0),
          collation_is_non_binary(false) {}
};

// Self-contained lowering descriptor for comparison, arbitrary-condition, and cross joins.
// Rebinds raw C ABI pointers inside plan_desc on copy/move.
struct JoinLoweringDesc {
    FragmentOpKind resolved_op_kind;
    TenzzaJoinKind join_kind;
    bool flipped_sides;
    bool is_cross_product;
    bool is_any_join;
    bool is_range_only;
    bool is_asof_join;
    bool is_single_join;
    bool has_residual_expr;
    bool collation_is_non_binary;
    TenzzaJoinVariant recommended_variant;
    TenzzaJoinPlanDesc plan_desc;
    std::vector<TenzzaJoinKeySpec> key_specs;
    LoweredExprProgram residual_program;

    JoinLoweringDesc()
        : resolved_op_kind(FragmentOpKind::HASH_JOIN),
          join_kind(TENZZA_JOIN_INNER),
          flipped_sides(false),
          is_cross_product(false),
          is_any_join(false),
          is_range_only(false),
          is_asof_join(false),
          is_single_join(false),
          has_residual_expr(false),
          collation_is_non_binary(false),
          recommended_variant(TENZZA_JOIN_VARIANT_AUTO) {
        std::memset(&plan_desc, 0, sizeof(plan_desc));
    }

    JoinLoweringDesc(const JoinLoweringDesc &other)
        : resolved_op_kind(other.resolved_op_kind),
          join_kind(other.join_kind),
          flipped_sides(other.flipped_sides),
          is_cross_product(other.is_cross_product),
          is_any_join(other.is_any_join),
          is_range_only(other.is_range_only),
          is_asof_join(other.is_asof_join),
          is_single_join(other.is_single_join),
          has_residual_expr(other.has_residual_expr),
          collation_is_non_binary(other.collation_is_non_binary),
          recommended_variant(other.recommended_variant),
          plan_desc(other.plan_desc),
          key_specs(other.key_specs),
          residual_program(other.residual_program) {
        SyncPointers();
    }

    JoinLoweringDesc &operator=(const JoinLoweringDesc &other) {
        if (this == &other) {
            return *this;
        }
        resolved_op_kind = other.resolved_op_kind;
        join_kind = other.join_kind;
        flipped_sides = other.flipped_sides;
        is_cross_product = other.is_cross_product;
        is_any_join = other.is_any_join;
        is_range_only = other.is_range_only;
        is_asof_join = other.is_asof_join;
        is_single_join = other.is_single_join;
        has_residual_expr = other.has_residual_expr;
        collation_is_non_binary = other.collation_is_non_binary;
        recommended_variant = other.recommended_variant;
        plan_desc = other.plan_desc;
        key_specs = other.key_specs;
        residual_program = other.residual_program;
        SyncPointers();
        return *this;
    }

    JoinLoweringDesc(JoinLoweringDesc &&other)
        : resolved_op_kind(other.resolved_op_kind),
          join_kind(other.join_kind),
          flipped_sides(other.flipped_sides),
          is_cross_product(other.is_cross_product),
          is_any_join(other.is_any_join),
          is_range_only(other.is_range_only),
          is_asof_join(other.is_asof_join),
          is_single_join(other.is_single_join),
          has_residual_expr(other.has_residual_expr),
          collation_is_non_binary(other.collation_is_non_binary),
          recommended_variant(other.recommended_variant),
          plan_desc(other.plan_desc),
          key_specs(std::move(other.key_specs)),
          residual_program(std::move(other.residual_program)) {
        SyncPointers();
    }

    JoinLoweringDesc &operator=(JoinLoweringDesc &&other) {
        if (this == &other) {
            return *this;
        }
        resolved_op_kind = other.resolved_op_kind;
        join_kind = other.join_kind;
        flipped_sides = other.flipped_sides;
        is_cross_product = other.is_cross_product;
        is_any_join = other.is_any_join;
        is_range_only = other.is_range_only;
        is_asof_join = other.is_asof_join;
        is_single_join = other.is_single_join;
        has_residual_expr = other.has_residual_expr;
        collation_is_non_binary = other.collation_is_non_binary;
        recommended_variant = other.recommended_variant;
        plan_desc = other.plan_desc;
        key_specs = std::move(other.key_specs);
        residual_program = std::move(other.residual_program);
        SyncPointers();
        return *this;
    }

    void SyncPointers() {
        plan_desc.keys = key_specs.empty() ? nullptr : &key_specs[0];
        plan_desc.num_keys = static_cast<uint32_t>(key_specs.size());
        plan_desc.residual_expr_or_null =
            (has_residual_expr && residual_program.ok) ? &residual_program.program : nullptr;
    }
};

struct ColumnDataScanLoweringDesc {
    idx_t table_index;
    uint64_t row_count;
    uint64_t chunk_count;
    uint32_t column_count;
    bool has_materialized_collection;
    bool all_types_compatible;
    bool collation_is_non_binary;
    std::vector<LogicalType> column_types;
    std::vector<TenzzaDType> tenzza_dtypes;

    ColumnDataScanLoweringDesc()
        : table_index(0),
          row_count(0),
          chunk_count(0),
          column_count(0),
          has_materialized_collection(false),
          all_types_compatible(true),
          collation_is_non_binary(false) {}
};

// Split a lexicographic tuple into contiguous runs which fit the consuming
// descriptor. A multi-column run is represented by one non-null dense rank.
// Keeping a singleton in its original representation avoids a whole sort.
struct CompositeKeyLayout {
    explicit CompositeKeyLayout(size_t count, size_t slots = TENZZA_WINDOW_MAX_KEYS)
        : count_(count), stride_(1) {
        static_assert(TENZZA_WINDOW_MAX_KEYS > 1u, "key ranking must reduce width");
        if (!slots) throw InternalException("Composite key consumer has no key slots");
        while (Size() > slots) {
            stride_ = stride_ > count_ / TENZZA_WINDOW_MAX_KEYS ? count_ : stride_ * TENZZA_WINDOW_MAX_KEYS;
        }
    }

    size_t Size() const { return count_ ? 1u + (count_ - 1u) / stride_ : 0u; }
    size_t Begin(size_t slot) const { return slot * stride_; }
    size_t Width(size_t slot) const {
        const size_t remaining = count_ - Begin(slot);
        return remaining < stride_ ? remaining : stride_;
    }
    uint32_t Flags(size_t slot, uint32_t original) const {
        return Width(slot) == 1u ? original : TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
    }

private:
    size_t count_;
    size_t stride_;
};

struct WindowLoweringDesc {
    idx_t window_index;
    std::vector<TenzzaWindowSpec> window_specs;
    std::vector<TenzzaWindowFrameKind> frame_kinds;
    std::vector<TenzzaWindowBoundedFrameSpec> bounded_frame_specs;
    std::vector<uint8_t> has_bounded_frames;
    std::vector<TenzzaWindowExtFrameSpec> ext_frame_specs;
    std::vector<uint8_t> has_ext_frames;
    bool has_bounded_frame;
    TenzzaWindowBoundKind start_kind;
    TenzzaWindowBoundKind end_kind;
    int64_t start_offset;
    int64_t end_offset;
    bool all_frames_supported;
    bool collation_is_non_binary;
    int32_t window_status;
    std::string fail_reason;

    WindowLoweringDesc()
        : window_index(0),
          has_bounded_frame(false),
          start_kind(TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING),
          end_kind(TENZZA_WIN_BOUND_CURRENT_ROW),
          start_offset(0),
          end_offset(0),
          all_frames_supported(false),
          collation_is_non_binary(false),
          window_status(TENZZA_WIN_OK) {}

    const TenzzaWindowBoundedFrameSpec *BoundedFrameSpecFor(size_t idx) const {
        if (idx >= bounded_frame_specs.size() || idx >= has_bounded_frames.size() ||
            has_bounded_frames[idx] == 0u) {
            return nullptr;
        }
        return &bounded_frame_specs[idx];
    }
};

struct WindowQualifyTopKMatch {
    bool matched;
    const LogicalWindow *window_op;
    idx_t window_expr_idx;
    idx_t filter_expr_idx;
    TenzzaWindowFunc func_kind;
    int64_t qualify_k;
    bool strict_lt;

    WindowQualifyTopKMatch()
        : matched(false),
          window_op(nullptr),
          window_expr_idx(0),
          filter_expr_idx(0),
          func_kind(TENZZA_WIN_ROW_NUMBER),
          qualify_k(0),
          strict_lt(false) {}
};

struct SetOpLoweringDesc {
    idx_t table_index;
    bool setop_all;
    bool allow_out_of_order;
    bool collation_is_non_binary;
    int32_t window_status;
    TenzzaSetOpSpec spec;
    std::vector<LogicalType> output_types;

    SetOpLoweringDesc()
        : table_index(0),
          setop_all(false),
          allow_out_of_order(true),
          collation_is_non_binary(false),
          window_status(TENZZA_WIN_OK) {
        std::memset(&spec, 0, sizeof(spec));
    }
};

struct ExtendedAnalyticalOpDesc {
    bool recognized;
    bool ok;
    ExtendedAnalyticalOpFamily family;
    FragmentOpKind fragment_op_kind;
    LogicalOpClass op_class;
    TenzzaSupportCode support_code;
    int32_t native_status;
    bool requires_binary_collation;
    std::string op_summary;
    std::string selected_variant;
    std::string error_message;

    DelimJoinLoweringDesc delim;
    CteLoweringDesc cte;
    JoinLoweringDesc join;
    ColumnDataScanLoweringDesc column_data_scan;
    WindowLoweringDesc window;
    SetOpLoweringDesc set_op;

    ExtendedAnalyticalOpDesc()
        : recognized(false),
          ok(false),
          family(ExtendedAnalyticalOpFamily::NONE),
          fragment_op_kind(FragmentOpKind::SCAN),
          op_class(LogicalOpClass::SCAN_FILTER),
          support_code(TenzzaSupportCode::NOT_EVALUATED),
          native_status(0),
          requires_binary_collation(false) {}
};

// Mapping & validation helpers.
bool TryMapDuckDbJoinType(JoinType join_type, TenzzaJoinKind &out_kind,
                          bool &out_flipped_sides);
bool TryMapDuckDbComparisonToJoinRangeOp(ExpressionType cmp, TenzzaJoinRangeOp &out_op,
                                         bool &out_null_safe);
const char *JoinVariantToRegistryId(TenzzaJoinVariant variant);
const char *JoinVariantToFamily(TenzzaJoinVariant variant);
bool TryParseForcedJoinVariant(const std::string &forced, int32_t &out_hint);
bool JoinVariantSupportsKeys(int32_t hint, bool has_equi, bool has_non_equi, size_t num_conditions = 0u);
bool IsCoreJoinVariant(int32_t hint);
bool SupportsJoinConditions(const LogicalComparisonJoin &join);
bool SupportsJoinKeyLayout(TenzzaJoinKind kind, size_t count, bool has_equi, bool has_residual,
                           bool ordinary_equality);
inline uint32_t JoinNullSafeBit(size_t index) {
    // Wide plans retain all per-key flags. The legacy mask is just a prefix.
    return index < 32u ? (uint32_t(1) << index) : 0u;
}
const char *SetOpKindToName(TenzzaSetOpKind kind);
const char *WindowFrameKindToName(TenzzaWindowFrameKind kind);
const char *WindowBoundKindToName(TenzzaWindowBoundKind kind);

bool HasNonBinaryVarcharCollationInType(const LogicalType &type,
                                        std::string &found_collation);
bool HasNonBinaryVarcharCollationInExpr(const Expression &expr,
                                        std::string &found_collation);

// Window frame & function classifiers (strict fail-closed on unsupported frames/clauses).
bool TryParseBoundedRowsFrame(const BoundWindowExpression &expr,
                              TenzzaWindowBoundedFrameSpec &out_bounds,
                              std::string &fail_reason_out);
TenzzaWindowFrameKind ClassifyWindowFrame(const BoundWindowExpression &expr,
                                           TenzzaWindowBoundedFrameSpec &out_bounds,
                                           bool &out_has_bounded_frame,
                                           std::string &fail_reason_out);
TenzzaWindowFrameKind ClassifyWindowFrame(const BoundWindowExpression &expr,
                                           std::string &fail_reason_out);
bool TryMapWindowFunctionKind(const BoundWindowExpression &expr,
                              TenzzaWindowFunc &out_func,
                              std::string &fail_reason_out);
bool TryMatchWindowQualifyTopK(const LogicalFilter &filter,
                               WindowQualifyTopKMatch &out_match);
bool TryMapSetOpKind(LogicalOperatorType op_type, bool setop_all,
                     TenzzaSetOpKind &out_kind);

// Per-family lowering entrypoints.
bool LowerDelimOperator(const LogicalOperator &op, ExtendedAnalyticalOpDesc &out_desc);
bool LowerCteOperator(const LogicalOperator &op, ExtendedAnalyticalOpDesc &out_desc);
bool LowerJoinOrNestedLoopOperator(const LogicalOperator &op,
                                   ExtendedAnalyticalOpDesc &out_desc);
bool LowerColumnDataScanOperator(const LogicalOperator &op,
                                 ExtendedAnalyticalOpDesc &out_desc);
bool LowerWindowOperator(const LogicalWindow &op, ExtendedAnalyticalOpDesc &out_desc);
bool LowerSetOperationOperator(const LogicalSetOperation &op,
                               ExtendedAnalyticalOpDesc &out_desc);

// Unified dispatcher wired into FragmentPushdown::BuildFragmentGraph.
// Returns true iff `op` is handled by one of the 6 extended analytical families.
// Inspect `out_desc.ok` to distinguish valid lowering from fail-closed rejection.
bool TryLowerExtendedAnalyticalOperator(const LogicalOperator &op,
                                        ExtendedAnalyticalOpDesc &out_desc);

} // namespace tenzza
} // namespace duckdb
