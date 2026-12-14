// SPDX-License-Identifier: Apache-2.0
// Internal shared types, constants, and cross-TU planner helpers for native_plan_*.cpp (strict -std=c++11).
#pragma once

#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/main/attached_database.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include "duckdb/common/enums/logical_operator_type.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/function/scalar/string_common.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_column_data_get.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_distinct.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_empty_result.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_order.hpp"
#include "duckdb/planner/operator/logical_prepare.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/parser/constraints/not_null_constraint.hpp"
#include "duckdb/parser/constraints/unique_constraint.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace duckdb {
namespace tqex {
namespace native_plan_detail {

constexpr int32_t NATIVE_FILTER_ERROR = -1;

constexpr int32_t NATIVE_FILTER_IGNORED = -2;

constexpr int64_t NATIVE_ORDERED_MAX_WINDOW = 100000;

constexpr int64_t NATIVE_GROUPED_STRING_OUTPUT_MAX_ROWS = 4096;

constexpr int64_t NATIVE_GROUPED_COMPOSITE_OUTPUT_MAX_ROWS = 4096;

constexpr idx_t NATIVE_GROUPED_FILTER_MAX_CLAUSES = 64;

struct FilterClauseStorage {
    int32_t int32_value = 0;
    int64_t int64_value = 0;
    float float32_value = 0;
    double float64_value = 0;
    vector<int32_t> int32_values;
    vector<int64_t> int64_values;
    vector<float> float32_values;
    vector<double> float64_values;
};

enum class StageJoinSide : uint8_t { PROBE, BUILD };

struct StageMultiJoinColumn {
    StageMultiJoinColumn() = default;
    StageMultiJoinColumn(idx_t leaf_index_p, idx_t scan_index_p)
        : leaf_index(leaf_index_p), scan_index(scan_index_p) {
    }

    idx_t leaf_index = 0;
    idx_t scan_index = 0;
};

struct StageMultiJoinRevenueShape {
    struct Leaf {
        const LogicalOperator *source = nullptr;
        const LogicalGet *get = nullptr;
    };
    struct Node {
        bool leaf = false;
        idx_t leaf_index = 0;
        const LogicalComparisonJoin *join = nullptr;
        unique_ptr<Node> left;
        unique_ptr<Node> right;
        vector<idx_t> leaf_indices;
        vector<std::pair<StageMultiJoinColumn, StageMultiJoinColumn>>
            conditions;
    };

    const LogicalProjection *outer_projection = nullptr;
    const LogicalOrder *order = nullptr;
    vector<const LogicalProjection *> post_aggregate_projections;
    const LogicalAggregate *aggregate = nullptr;
    const LogicalOperator *aggregate_input = nullptr;
    vector<const LogicalFilter *> post_join_filters;
    const LogicalOperator *join_source = nullptr;
    vector<Leaf> leaves;
    unique_ptr<Node> root;
};

struct StageMultiJoinLeafFilter {
    vector<NativeFilterClauseSpec> filter_clauses;
    vector<idx_t> filter_scan_indices;
    vector<int32_t> filter_scalar_types;
    int32_t filter_root_index = -1;
    vector<NativeStringFilterSpec> string_filters;
};

struct StageMultiJoinRevenueRoles {
    struct ResidualStringPredicate {
        StageMultiJoinColumn column;
        string literal;
    };

    vector<StageMultiJoinColumn> groups;
    vector<bool> group_extract_year;
    vector<LogicalType> group_types;
    vector<ResidualStringPredicate> residual_string_predicates;
    // Non-negative values reference residual_string_predicates; -1 is AND
    // and -2 is OR. The stream is postfix and therefore shape-preserving.
    vector<int32_t> residual_boolean_postfix;
    StageMultiJoinColumn price;
    StageMultiJoinColumn discount;
    StageMultiJoinColumn supply_cost;
    StageMultiJoinColumn quantity;
    bool profit_expression = false;
    StageMultiJoinColumn case_string_column;
    string case_string_literal;
    bool ratio_expression = false;
    idx_t ratio_public_output_index = 0;
    vector<StageMultiJoinLeafFilter> leaf_filters;
    vector<idx_t> public_output_sources;
    vector<LogicalType> public_output_types;
    vector<idx_t> order_sources;
    vector<bool> order_descending;
    vector<bool> order_nulls_first;
    bool revenue_nulls_first = false;
    // Exact fixed-point product SUM used by scalar-HAVING plans. Unlike the
    // revenue expression this multiplies the two raw carriers without the
    // percentage subtraction. The product is intentionally kept in an INT64
    // morsel slot; both grouped and global SUM states widen it to INT128.
    bool direct_product_expression = false;
    uint8_t direct_product_width = 18;
    uint8_t direct_product_scale = 0;
    bool dynamic_sum_having = false;
    uint64_t having_numerator = 0;
    uint64_t having_denominator = 1;
};

struct StageMultiJoinSlotBinding {
    StageMultiJoinSlotBinding() = default;
    StageMultiJoinSlotBinding(StageMultiJoinColumn column_p,
                              NativeSlotId slot_p)
        : column(std::move(column_p)), slot(slot_p) {
    }

    StageMultiJoinColumn column;
    NativeSlotId slot = NATIVE_STAGE_INVALID_ID;
};

struct StageMultiJoinPipeline {
    NativeStageId node = NATIVE_STAGE_INVALID_ID;
    vector<StageMultiJoinSlotBinding> bindings;
};

struct OrderedFilteredScanShape {
    const LogicalProjection *outer_projection = nullptr;
    const vector<BoundOrderByNode> *orders = nullptr;
    const LogicalProjection *order_projection = nullptr;
    const LogicalGet *get = nullptr;
    vector<idx_t> projection_sources;
    int64_t limit = -1;
    int64_t offset = 0;
    bool has_limit_wrapper = false;
    int64_t limit_wrapper_limit = -1;
    int64_t limit_wrapper_offset = 0;
};

int64_t NativeGroupedMaxGroups();
NativePlanCandidate Unsupported(const LogicalOperator &plan, const string &message);
NativePlanCandidate UnsupportedExpression(const LogicalOperator &plan, const string &message,
                                          const string &plan_path = string());
NativePlanCandidate GroupedNotWired(const string &message);
bool TryMapAggregateScalarType(const LogicalType &type, int32_t &scalar_type);
bool TryMapGroupedKeyScalarType(const LogicalType &type, int32_t &scalar_type);
bool TryMapEncodedGroupKeyScalarType(const LogicalType &type, int32_t &scalar_type);
bool TryNormalizeBinaryVarcharCollation(const LogicalType &type,
                                        string &collation);
bool IsEligibleDirectBaseVarcharDictionarySource(const LogicalGet &get,
                                                 idx_t output_source);
bool AddPrimaryScanVarcharDictionaryRequest(NativePlan &plan,
                                            const LogicalGet &get,
                                            idx_t output_source);
bool StringFilterSupportsDictionaryLut(
    const NativeStringFilterSpec &filter);
void AddPrimaryScanVarcharDictionaryRequestsForStringFilters(
    NativePlan &plan, const LogicalGet &get);
bool ContainsSource(const vector<idx_t> &sources, idx_t source);
bool StringTransformSupportsDictionaryCategories(
    const NativeStringTransformSpec &transform);
idx_t GroupedPlanAggregateSourceOffset(const NativePlan &plan);
bool CanUseOrderedPersistentTopNPlan(const NativePlan &plan);
void ConfigureVarcharDictionaryRawRequirements(NativePlan &plan);
bool TryMapLinearAggregateScalarType(const LogicalType &type, int32_t &scalar_type);
bool TryResolveGroupedScanBinding(const LogicalOperator &source,
                                  const BoundColumnRefExpression &reference,
                                  const LogicalGet &get, idx_t &scan_index,
                                  string &error);
bool IsStringLengthFunction(const BoundFunctionExpression &function);
bool TryResolveLengthTransformInput(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, idx_t &scan_index, int32_t &kind, string &error);
bool TryLowerLengthTransform(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, NativePlan &plan, idx_t &output_index,
    string &error);
bool TryLowerDelimitedCaptureTransform(
    const BoundFunctionExpression &function,
    const LogicalOperator &scan_source, const LogicalGet &get,
    NativePlan &plan, idx_t &output_index, string &error);
bool TryLowerStringCaseKey(
    const Expression &expression, const LogicalOperator &scan_source,
    const LogicalGet &get, NativePlan &expression_plan,
    NativeGroupedKeySpec &key_spec, string &error);
bool TryLowerGroupedAggregateSpec(const BoundAggregateExpression &aggregate, const LogicalGet &get,
                                  const LogicalOperator &scan_source,
                                  NativePlan &transform_plan,
                                  NativeGroupedAggregateSpec &spec, string &error);
bool TryMapGroupedProjectionPermutation(
    const LogicalProjection &projection, const LogicalOperator &child,
    vector<idx_t> &sources, string &error);
bool TryValidateCanonicalGroupingSet(const LogicalAggregate &aggregate,
                                     string &error);
bool IsSignedFixedWidthInteger(const LogicalType &type);
bool TryGetExactSignedIntegerConstant(const BoundConstantExpression &constant,
                                      int64_t &value);
NativePlanCandidate LowerGroupedTopNScan(const LogicalOperator &root);
NativePlanCandidate LowerGroupedUnorderedLimitScan(const LogicalOperator &root);
bool IsStrictInternalIntegralWrapper(const BoundFunctionExpression &function);
bool IsStrictInternalStringWrapper(const BoundFunctionExpression &function);
const Expression *StripInternalIntegralWrappers(const Expression *expression);
const Expression *StripInternalGroupedKeyWrappers(const Expression *expression);
bool PeelGroupedIdentityProjectionChain(
    const LogicalOperator *&source,
    const LogicalProjection *&first_projection,
    const LogicalProjection *&last_projection, string &error);
bool ProjectionMatchesChildBindings(const LogicalProjection &projection, const LogicalOperator &child,
                                   string &error);
bool PeelIdentityProjectionChain(const LogicalOperator *&source, const LogicalProjection *&first_projection,
                                 const LogicalProjection *&last_projection, string &error);
bool TryExtractConstantLimit(const BoundLimitNode &node, int64_t &value, string &error,
                             const string &what);
bool TryMapSortScalarType(const LogicalType &type, int32_t &scalar_type);
bool TryMapFilterScalarType(const LogicalType &type, int32_t &scalar_type);
bool TryMapFilterComparison(ExpressionType comparison, int32_t &result);
optional_idx FindScanColumn(const LogicalGet &get, idx_t primary_column);
unique_ptr<TableFilterSet> CopyNativeScanFilters(const LogicalGet &get, bool accelerate_contains = false);
bool StorageOwnsGroupedComparison(const TableFilter &filter, const LogicalType &type);
bool NativeScanOwnsIntegerComparison(const NativeScanSpec &scan,
                                     idx_t scan_index,
                                     const TableFilter &filter);
idx_t NativeScanColumnCount(const LogicalGet &get);
const LogicalType &NativeScanColumnType(const LogicalGet &get, idx_t scan_index);
vector<LogicalType> NativeScanOutputTypes(const LogicalGet &get);
int32_t FilterBatchScalarType(int32_t filter_scalar_type);
int32_t AppendNativeFilter(const TableFilter &filter, idx_t filter_column,
                           const LogicalType &column_type, NativePlan &plan,
                           string &error);
bool ConjoinNativeFilterRoot(NativePlan &plan, int32_t next,
                             int32_t &root, string &error);
int32_t AppendNativeResidualFilter(const Expression &expression,
                                   const LogicalGet &get, NativePlan &plan,
                                   string &error);
bool AppendNativeStringFilter(const TableFilter &filter, idx_t filter_column,
                              NativePlan &plan, string &error);
int32_t FilterInt32Value(const Value &value, int32_t scalar_type);
int64_t FilterInt64Value(const Value &value, int32_t scalar_type);
vector<tqex_filter_clause> BuildFilterClauses(
    const vector<NativeFilterClauseSpec> &source_clauses,
    vector<FilterClauseStorage> &storage);
vector<tqex_filter_clause> BuildFilterClauses(
    const NativePlan &plan, vector<FilterClauseStorage> &storage);
bool TryMapExpressionScalarType(const LogicalType &type, int32_t &expression_type,
                                int32_t &batch_type);
bool TryResolveDateTruncOpcode(const BoundFunctionExpression &function,
                               const LogicalType &return_type,
                               int32_t &opcode,
                               int32_t &result_expr_type,
                               string &error);
idx_t FindOrAddExpressionInput(NativePlan &plan, idx_t scan_index, int32_t batch_type);
string NativeExpressionCseSummary(const NativePlan &plan);
bool AppendExpressionInstructions(const Expression &expression, const LogicalGet &get,
                                  NativePlan &plan, string &error,
                                  const LogicalOperator *input_source = nullptr);
bool TryMapAggregateKind(const BoundAggregateExpression &aggregate, int32_t &kind);
const Expression *StripNativeCasts(const Expression *expression);
bool IsAggregateColumnReference(const Expression *expression, idx_t aggregate_table_index,
                                idx_t aggregate_column_index);
NativePlanCandidate LowerLinearAggregateScan(const LogicalOperator &root);
bool TryStageStringConstant(const Expression &expression, string &value);
bool TryStageIntegerConstant(const Expression &expression, int32_t &value);
bool TryStageDateConstant(const Value &constant, date_t &value);
bool ParseStageDateWindow(const TableFilter &filter, bool &saw_lower,
                          bool &saw_upper, date_t &lower, date_t &upper);
const TableFilter *StageUnwrapOptionalTableFilter(const TableFilter &filter);
bool IsStageDerivedDateUpperFilter(const TableFilter &filter,
                                   date_t expected_upper);
bool IsStageDerivedStringSetFilter(const TableFilter &filter,
                                   const vector<string> &expected);
bool TryResolveStageAggregateBinding(ColumnBinding binding,
                                     const LogicalOperator &source,
                                     const LogicalAggregate &aggregate,
                                     idx_t &output_index, string &error);
bool TryResolveStageAggregateOutput(const Expression &expression,
                                    const LogicalOperator &source,
                                    const LogicalAggregate &aggregate,
                                    idx_t &output_index, string &error);
bool ValidateStageGroupedScan(const LogicalGet &get, string &error);
unique_ptr<NativeScanSpec> CopyStageGroupedScan(const LogicalGet &get);
NativeStageStringBoolRuntimeSpec MakeStageStringBool(
    NativeSlotId input_slot, NativeSlotId output_slot, int32_t kind,
    const string &literal);
void AddStageExpressionColumn(
    vector<tqex_expression_instruction> &instructions, int32_t input_index,
    int32_t scalar_type);
void AddStageExpressionConstant(
    vector<tqex_expression_instruction> &instructions, int32_t scalar_type,
    int64_t value);
void AddStageExpressionDoubleConstant(
    vector<tqex_expression_instruction> &instructions, double value);
void AddStageExpressionOp(vector<tqex_expression_instruction> &instructions,
                          int32_t opcode, int32_t result_type);
void AddStageExpressionOutput(NativeStageEvaluateRuntimeSpec &runtime,
                              NativeSlotId output_slot,
                              int64_t instruction_offset,
                              int32_t result_type);
const LogicalGet *FindStageUnaryBaseGet(const LogicalOperator &source,
                                        const LogicalFilter **filter);
bool IsStageGroupedJoinCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageGroupedJoinScan(const LogicalOperator &root);
const LogicalOperator *PeelStageRevenueUnary(const LogicalOperator *source);
bool IsExactStageRevenueDecimal(const LogicalType &type, uint8_t width,
                                uint8_t scale, PhysicalType physical);
bool IsStageRevenueTopNCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageRevenueTopN(const LogicalOperator &root);
bool IsStageSevenKeyRevenueCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageSevenKeyRevenueTopN(
    const LogicalOperator &root);
bool operator==(const StageMultiJoinColumn &left,
                const StageMultiJoinColumn &right);
void StageMultiJoinAddUnique(vector<StageMultiJoinColumn> &columns,
                             const StageMultiJoinColumn &column);
bool CollectStageMultiJoinTree(
    const LogicalOperator *source, StageMultiJoinRevenueShape &shape,
    unique_ptr<StageMultiJoinRevenueShape::Node> &result, string &error);
bool TryResolveStageMultiJoinColumn(
    const BoundColumnRefExpression &reference,
    const StageMultiJoinRevenueShape &shape, StageMultiJoinColumn &column,
    string &error);
const Expression *ResolveStageMultiJoinAggregateInput(
    const Expression &expression, const StageMultiJoinRevenueShape &shape,
    string &error);
bool TryResolveStageMultiJoinAggregateColumn(
    const Expression &expression, const StageMultiJoinRevenueShape &shape,
    StageMultiJoinColumn &column, string &error);
bool StageMultiNodeContainsLeaf(
    const StageMultiJoinRevenueShape::Node &node, idx_t leaf_index);
bool ParseStageMultiJoinConditions(
    StageMultiJoinRevenueShape::Node &node,
    const StageMultiJoinRevenueShape &shape, string &error);
bool ParseStageMultiJoinLeafFilters(
    const StageMultiJoinRevenueShape &shape,
    StageMultiJoinRevenueRoles &roles, string &error);
NativeStageSlotType StageMultiJoinSlotType(const LogicalType &type,
                                           bool nullable);
NativeSlotId RequireStageMultiJoinSlot(
    const StageMultiJoinPipeline &pipeline,
    const StageMultiJoinColumn &column);
unique_ptr<NativePlan> BuildStageMultiJoinRevenuePlan(
    const StageMultiJoinRevenueShape &shape,
    const StageMultiJoinRevenueRoles &roles, string &error);
bool IsStageMultiJoinRevenueCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageMultiJoinRevenue(
    const LogicalOperator &root);
NativeStageSlotType StageGroupedSemiResultSlotType(
    const LogicalType &type);
bool IsStageGroupedSemiTopNCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageGroupedSemiTopN(
    const LogicalOperator &root);
const Expression *ResolveStageSemiUnaryExpression(
    const Expression &expression, const LogicalOperator &source,
    const LogicalOperator &stop, string &error);
bool IsStageCorrelatedSemiCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageCorrelatedSemiScan(
    const LogicalOperator &root);
bool IsStageNestedCountLeftCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageNestedCountLeftScan(
    const LogicalOperator &root);
NativePlanCandidate LowerGroupedAggregateScan(const LogicalOperator &root);
bool TryGetNumericConstant(const Expression &expression, double &value);
bool TryGetStringConstant(const Expression &expression, string &value);
bool TryExactNumericConstant(const Expression &expression, double &value);
NativePlanCandidate LowerJoinUngroupedAggregate(const LogicalOperator &root);
NativePlanCandidate LowerUngroupedAggregateScan(const LogicalOperator &root);
NativePlanCandidate LowerExpressionGet(const LogicalOperator &root);
NativePlanCandidate LowerFilteredScan(const LogicalOperator &root);
bool TryParseOrderedFilteredScanShape(const LogicalOperator &root, OrderedFilteredScanShape &shape,
                                      string &error);
NativePlanCandidate LowerOrderedFilteredScan(const LogicalOperator &root);
bool LooksLikeLateMaterializedOrderedScan(const LogicalOperator &root);
NativePlanCandidate LowerLateMaterializedOrderedScan(const LogicalOperator &root);
bool IsStageCorrelatedMinTopNCandidate(const LogicalOperator &root);
const LogicalOperator *PeelStageCorrelatedMinUnary(
    const LogicalOperator *source);
NativePlanCandidate LowerStageCorrelatedMinTopN(
    const LogicalOperator &root);
bool IsStageCorrelatedExtremaTopNCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageCorrelatedExtremaTopN(
    const LogicalOperator &root);
bool LooksLikeStageMarkDistinctTopN(const LogicalOperator &root);
NativePlanCandidate LowerStageMarkDistinctTopN(const LogicalOperator &root);
bool IsStageCountryAntiAvgCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageCountryAntiAvg(
    const LogicalOperator &root);
bool IsStageCorrelatedAvgCandidate(const LogicalOperator &root);
NativePlanCandidate LowerStageCorrelatedAvg(const LogicalOperator &root);
bool StageSameBoundTable(const LogicalGet &left, const LogicalGet &right);
bool FindStageScalarHavingFraction(
    const LogicalOperator &node, uint64_t &numerator,
    uint64_t &denominator, uint32_t &matches);
bool LooksLikeStageScalarHavingSum(const LogicalOperator &root);
NativePlanCandidate LowerStageScalarHavingSum(const LogicalOperator &root);
bool LooksLikeStageMaterializedRevenueMax(const LogicalOperator &root);
NativePlanCandidate LowerStageMaterializedRevenueMax(
    const LogicalOperator &root);
bool LooksLikeStageCompositeCorrelatedSum(const LogicalOperator &root);
NativePlanCandidate LowerStageCompositeCorrelatedSum(
    const LogicalOperator &root);

} // namespace native_plan_detail
} // namespace tqex
} // namespace duckdb
