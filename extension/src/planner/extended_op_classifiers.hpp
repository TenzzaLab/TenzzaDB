// SPDX-License-Identifier: Apache-2.0
// Aggregate semantics and ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Pure planner-side extended operator classifiers, window frame/range/default AST
// extractors, aggregate capability/distinct/HLL/relational-ext/temporal validators,
// and ExecNode IR builders (Slice S-5B1d).
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12); ZERO SC-08 violations.
#pragma once

#include "../../../engine/common/semantics/ordered_float.hpp"
#include "plan/exec_ir.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/fragment_pushdown.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_window_api.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {

class BoundOrderModifier;
class ClientContext;

namespace tenzza {

class TzdbTableHandle;

struct CreateSortKeyItem {
    const Expression *expr;
    bool desc;
    bool nulls_first;

    CreateSortKeyItem() : expr(nullptr), desc(false), nulls_first(false) {}
    CreateSortKeyItem(const Expression *e, bool d, bool nf)
        : expr(e), desc(d), nulls_first(nf) {}
};

// 0. Shared Pure AST, Binding, Spec & ExecNode IR Helpers
void CollectExprColumnBindings(const Expression &expr, std::unordered_set<uint64_t> &keys_out);
idx_t PickNextSyntheticTableIndex(const vector<ColumnBinding> &bindings, idx_t floor_idx, idx_t offset);
ExecExtendedAggSpec BuildExecExtendedAggSpecFromDesc(const ExtendedAggItemDesc &cls, bool force_extended_op);
int32_t StreamingQuantileKind(const BoundWindowExpression &w, std::vector<double> &params);
void BuildWindowGroupedAggExecNode(unique_ptr<BoundAggregateExpression> ba, const LogicalType &ret_type,
                                   idx_t synth_tbl, uint64_t num_groups, bool ungrouped,
                                   const char *err_prefix, ExecNode &out_node,
                                   const BoundWindowExpression *frame = nullptr);

// 1. M4 General Window Pure Classifiers (NeedsM4GeneralWindow / ClassifyM4GeneralWindowFrame in gpu_capability_contract.hpp)
bool TryExtractWindowDefaultBitsM4(const Expression &expr, const LogicalType &val_ltype,
                                   TenzzaDType val_dtype, int64_t &bits_out);
bool M4WindowFuncNeedsValueArg(TenzzaWindowFunc func_kind);
bool M4WindowReturnsAllNullOnSqlNullArg(TenzzaWindowFunc func_kind);
bool TryResolveM4WindowKernelOutDType(TenzzaWindowFunc func_kind, LogicalTypeId ret_type_id,
                                      TenzzaDType val_dtype, TenzzaDType &out_dtype);

// 2. M4 General Aggregate Pure Classifiers (TryExtractStringAggSeparator / LowerMultiQuantileParams in gpu_capability_contract.hpp)
bool IsM4GeneralAggOp(TenzzaAggOpKind op);
bool NodeHasM4GeneralAggregates(const ExecNode &node);
void PartitionM4GeneralAggIndices(const ExecNode &node, std::vector<size_t> &non_m4_indices,
                                  std::vector<size_t> &m4_indices);
ExecNode BuildM4BaseAggregateNode(const ExecNode &node, const std::vector<size_t> &non_m4_indices);
bool IsUnsupportedM4QuantileContTypes(const LogicalType &ret_type, const LogicalType &val_type);

// 3. Whole-Partition, Framed Window & Frame-Bounds Pure Classifiers
bool IsRangeOffsetBoundaryWindow(WindowBoundary b);
bool IsGroupsBoundaryWindow(WindowBoundary b);
bool IsCoreDirectWindowAggName(const std::string &lname, size_t nargs, const LogicalType &ret_type);
unique_ptr<BoundAggregateExpression> BuildWindowBoundAggExpr(const BoundWindowExpression &wexpr);
unique_ptr<BoundAggregateExpression> BuildWholePartBoundAgg(const BoundWindowExpression &wexpr);
std::unordered_set<size_t> WholePartitionOrderSlots(const ExecNode &node, const vector<ColumnBinding> &bindings);
bool IsWholePartNullArgEmptyDefault(const BoundWindowExpression &wexpr);
bool IsWholePartCountDistinctSingleArg(const BoundWindowExpression &wexpr);
bool ValidateWindowKeysAndFrameSpec(const BoundWindowExpression &wexpr, std::string &fail_out);
bool TryMatchRangeOrderArithInterval(const Expression &bound_expr, const Expression *order_expr,
                                     bool &is_add_out, interval_t &iv_out, bool &iv_is_null_out);
bool TryParseFixedOffsetTimezoneMicros(const std::string &zone, int64_t &offset_us_out);
bool IsUtcTimezoneName(const std::string &zone);
bool IsCalendarOrWideRangeWindow(const BoundWindowExpression &wexpr, std::string &fail_reason_out);
bool IsFramedDistinctOrExtendedWindow(const BoundWindowExpression &wexpr, std::string &fail_reason_out);
unique_ptr<BoundAggregateExpression> BuildFramedWindowAggProto(const BoundWindowExpression &wexpr,
                                                               bool &synthetic_fl_out);
struct MovingQuantilePlan {
    int64_t min_rows = 0, max_rows = 0;
    int64_t trailing_width = -1, peer_start_offset = -1;
    bool floating = false, keep_current = false;
};
struct WindowRadixLayout { int64_t mask, shift; uint32_t bins; };
WindowRadixLayout WindowPayloadLayout(ClientContext &client, const BoundWindowExpression &window, uint64_t rows);
MovingQuantilePlan PlanMovingQuantile(const BoundWindowExpression &window, uint64_t rows);
bool BindAscendingWindowQuantile(BoundAggregateExpression &agg);
void CollectFramedAggNeededBindings(const BoundAggregateExpression &ba_proto,
                                    std::unordered_set<uint64_t> &needed_out);

// 4. HLL & Extended Aggregate Pure Classifiers (IsSupportedHllInputType in gpu_capability_contract.hpp)
enum class HllExtScalarOpKind : uint8_t { NONE = 0, HLL = 1, PRODUCT = 2, ENTROPY = 3 };
enum class HllExtDispatchKind : uint8_t {
    UNSUPPORTED = 0, RELATIONAL_EXT = 1, SCALAR_HLL_PROD_ENTROPY = 2,
    SORT_KEY_ARG_MIN_MAX = 3, ORDERED_PICK = 4, ORDERED_MODE = 5, NON_DOUBLE_MULTI_QUANTILE_CONT = 6, ORDERED_FLOAT = 7
};
struct HllExtDispatchInfo {
    HllExtDispatchKind kind;
    ::tenzza::common::ordered_float::Kind ordered_float_op = ::tenzza::common::ordered_float::None;
    bool flip_direction, pick_last, keep_null_x;
    HllExtDispatchInfo() : kind(HllExtDispatchKind::UNSUPPORTED), flip_direction(false), pick_last(false), keep_null_x(false) {}
};
bool IsArgMinMaxAggName(const std::string &lname);
bool IsOrderedPickAggName(const std::string &lname);
bool TryMatchCreateSortKeyArg(const Expression &expr, std::vector<CreateSortKeyItem> &out_items);
bool IsNonDoubleMultiQuantileCont(const BoundAggregateExpression &ba);
bool IsZeroOnEmptyAggregate(const BoundAggregateExpression &ba);
::tenzza::common::ordered_float::Kind OrderedFloatOp(const BoundAggregateExpression &ba);
bool IsHllExtAggregate(const BoundAggregateExpression &ba);
bool IsFastNativeHllExtNodeEligible(const ExecNode &node);
uint64_t ComputeFastHllInitGroupCap(const ExecNode &node, uint64_t input_rows);
TenzzaAggOpKind ResolveOrderedArgFastAggOp(bool desc, bool keep_null_x);
void ExtractOrderBySortKeyItems(const BoundOrderModifier &order_bys, std::vector<CreateSortKeyItem> &out_items);
void ApplySortKeyDirectionFlip(const std::vector<CreateSortKeyItem> &raw, bool flip,
                               std::vector<CreateSortKeyItem> &out);
HllExtScalarOpKind ClassifyHllExtScalarOp(const std::string &lname, TenzzaAggOpKind &op_out,
                                          TenzzaDType &out_dtype, bool &zero_fill_out, const char *&tag_out);
HllExtDispatchInfo ClassifyHllExtAggDispatch(const BoundAggregateExpression &ba,
                                             std::vector<CreateSortKeyItem> &sort_items_out);
bool PrepareNonDoubleMultiQuantileContPlan(const BoundAggregateExpression &ba,
                                           std::vector<TenzzaAggExtSpec> &ranks, bool &needs_ts_cast_out,
                                           TenzzaDType &kernel_dt_out, LogicalType &kernel_lt_out);

// 5. Distinct Aggregate Pure Classifiers & AST Normalizers
bool IsOrderInsensitiveAggName(const std::string &lower_name);
bool IsIdempotentDistinctAggName(const std::string &lower_name);
bool IsCustomDistinctAggregate(const BoundAggregateExpression &ba);
bool NeedsCustomDistinctAggExec(const ExecNode &node);
bool NeedsFullCustomDistinctExec(const ExecNode &node);
unique_ptr<BoundAggregateExpression> CloneAggregateNormalized(
    const BoundAggregateExpression &ba, bool strip_distinct, bool strip_order_by,
    bool strip_filter, vector<unique_ptr<Expression>> *override_children);
ExecExtendedAggSpec BuildExecExtSpecFromAgg(const BoundAggregateExpression &ba);
ExecNode RewriteNormalizedDistinctAggNode(const ExecNode &node);
void ClassifyCustomDistinctAggLayout(const BoundAggregateExpression &ba, bool &is_multi_cnt_out,
                                     bool &allow_null0_out, size_t &nval_out, bool &has_ord_out);

// 6. Relational-Ext Pure Classifiers & Scalar Param Validators
bool IsRegrAggName(const std::string &lname);
bool IsRelationalExtAggregate(const BoundAggregateExpression &ba);
struct TopKListAggParams {
    bool is_minmax, is_max, allow_null_val;
    Value length;
    int64_t ValidatedLength() const;
};
TopKListAggParams ParseTopKListAggParams(ClientContext &client, const BoundAggregateExpression &ba,
                                         const std::string &lname);
void ParseLimitPercentParams(ClientContext &client, const ExecNode &node, bool &has_pct_out,
                             double &pct_val_out, bool &has_expr_cnt_out, uint64_t &expr_cnt_out,
                             uint64_t &offset_out);

// 7. Extended Temporal Pure Validation Classifiers
bool IsTemporalExtractOrTruncFuncName(const std::string &lname, size_t arity);
bool IsDateTruncTemporalArgId(LogicalTypeId id);
bool IsSubSecDateTruncUnit(const std::string &lu);
bool IsSupportedDateTruncUnit(const std::string &lu);
void ValidateTimeBucketIntervalOrThrow(const interval_t &iv);
bool ResolveIntervalDateTruncDivisors(const std::string &lu, int64_t &m_div_out,
                                      int64_t &d_div_out, int64_t &u_div_out);
bool ValidateDateTruncForExec(const BoundFunctionExpression &fn, std::string &fail_reason);
bool ValidateTimeBucketForExec(const BoundFunctionExpression &fn, bool &matched,
                               std::vector<size_t> &child_indices_to_validate, std::string &fail_reason);
bool IsSupportedExtendedTemporalAddSubExpr(const BoundFunctionExpression &fn, const std::string &lname);
bool ShouldKeepConstTemporalChild(const BoundFunctionExpression &fn, const std::string &lname,
                                  size_t child_idx, bool &invalid_out);

// 8. Pure Static AST Matchers & SIP/Hash/Row/SmallDomain Classifiers (ZT-02)
struct PlannerSipTzdbColSpec {
    idx_t rel_col_idx;
    uint32_t tzdb_col_idx;
    bool is_row_id;
    bool is_varchar;
    LogicalType logical_type;
    TenzzaDType dtype;
    PlannerSipTzdbColSpec()
        : rel_col_idx(0),
          tzdb_col_idx(0u),
          is_row_id(false),
          is_varchar(false),
          logical_type(LogicalType::BIGINT),
          dtype(TENZZA_DTYPE_I64) {}
};

struct PlannerSipProbeTzdbPlan {
    bool valid;
    const ExecNode *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    std::vector<const ExecNode *> proj_chain;   // top-down
    std::vector<const ExecNode *> filter_chain; // top-down
    std::vector<idx_t> scan_out_rel_cols;
    std::vector<PlannerSipTzdbColSpec> batch_cols;
    std::unordered_map<idx_t, size_t> rel_to_batch_slot;
    std::vector<PlannerSipTzdbColSpec> scan_out_specs;
    std::unordered_map<uint64_t, uint32_t> root_bind_to_tzdb_col;
    std::unordered_map<uint64_t, LogicalType> root_bind_to_type;
    PlannerSipProbeTzdbPlan() : valid(false), scan_node(nullptr) {}
};

// Pure planner-side SIP probe TZDB plan analyzer (SC-12: zero executor/ dependency).
// Resolves `.tzdb` handles via `GetTzdbHandleFromBindData` / `TzdbRegistry::Instance().FindForDuckTable`.
bool AnalyzeSipProbeTzdbPlan(const ExecNode &probe_root, PlannerSipProbeTzdbPlan &out,
                             ClientContext *client_opt = nullptr);

// Parses `parse_path`/`parse_dirname`/`parse_filename` separator argument into engine sep_kind
// (0 = null/default, 1 = system/forward_slash, 2 = backslash).
bool ResolvePathSepKind(ClientContext *client_opt, const Expression &sep_expr,
                        uint32_t &sep_kind_out);

// Resolves DuckDB LogicalType to the GPU multi-arg `hash(...)` argument tag byte.
bool ResolveHashArgTag(const LogicalType &t, uint8_t &tag_out);

// Matches `row(a, b, ...)` / `struct_pack(...)` composite-key pack expressions.
bool MatchRowStructPackExpr(const Expression &expr, std::vector<const Expression *> &fields_out);

// Pure AST descriptor for bounded-domain temporal extract / strftime group-key narrowing.
struct PlannerSmallDomainExtractSpec {
    bool active;
    bool is_strftime;
    TenzzaExprOp extract_op;
    const Expression *arg_expr;
    LogicalType narrow_type;
    TenzzaDType narrow_dtype;
    std::string strftime_fmt;
    uint64_t est_max_ndv;
    PlannerSmallDomainExtractSpec()
        : active(false),
          is_strftime(false),
          extract_op(TENZZA_EOP_EXTRACT_MINUTE),
          arg_expr(nullptr),
          narrow_type(LogicalType::UTINYINT),
          narrow_dtype(TENZZA_DTYPE_U8),
          est_max_ndv(0ULL) {}
};

bool MatchSmallDomainExtractExpr(const Expression &expr, PlannerSmallDomainExtractSpec &spec_out);

} // namespace tenzza
} // namespace duckdb
