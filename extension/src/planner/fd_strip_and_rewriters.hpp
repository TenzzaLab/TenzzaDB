// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Prebound composite COUNT(DISTINCT) planning changes: MITNAR-1.0, TenzzaLab 2026.
// Consolidated pure planner AST rewriters and plan-time expression validators:
//   1. Functional-Dependency & Constant Group-Key Stripping (with ZoneMap interval proofs)
//   2. Constant-String CASE Enum-Key & Compressed-Materialization CASE Rewriting
//   3. Conditional Zero-Literal VARCHAR CASE & Composite COUNT(DISTINCT) AST Matchers
//   4. Plan-time STRFTIME / REGEXP / REGEXP_REPLACE / SPLIT_PART / INTERVAL Validators
// Strict -std=c++11; SC-12 pure planner/ header (ZERO executor/ includes).
#pragma once

#include "plan/exec_ir.hpp"
#include "planner/expr_program_lowerer.hpp"

#include "duckdb/common/types.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {

class BoundFunctionExpression;
class ClientContext;

namespace tenzza {

// ---------------------------------------------------------------------------
// 1. Functional-Dependency & Constant Group-Key Stripping
// ---------------------------------------------------------------------------

enum class FdStripKeyKind : uint8_t {
    KEEP_KEY = 0u,
    STRIP_CONST = 1u,
    STRIP_FD = 2u,
};

struct FdStrippedAggPlan {
    ExecNode reduced_agg;
    std::vector<FdStripKeyKind> strip_kinds;
    std::vector<uint8_t> is_canonical_bare;
    std::vector<size_t> kept_orig_indices;
    std::vector<size_t> orig_k_to_kept_pos;
    std::vector<unique_ptr<Expression>> resolved_keys;
    std::unordered_map<uint64_t, size_t> canonical_bare_bind_to_orig_k;
};

// Remaps BOUND_REF indices in-place while leaving BOUND_COLUMN_REF untouched.
bool RemapBoundRefsAllowColRefInPlace(Expression &expr,
                                      const std::unordered_map<idx_t, idx_t> &ref_remap);

// Pure AST analyzer & reduced-plan builder for FD & constant group-key stripping.
// Returns true iff at least one redundant key can be stripped safely.
bool TryBuildFdStrippedAggPlan(ClientContext *client_or_null, const ExecNode &node,
                               bool groups_can_be_pruned, FdStrippedAggPlan &plan_out);

bool TryBuildFdStrippedAggPlan(ClientContext &client, const ExecNode &node,
                               bool groups_can_be_pruned, FdStrippedAggPlan &plan_out);

struct PrebuiltFdStrippedAggPlan {
    std::shared_ptr<FdStrippedAggPlan> unpruned;
    std::shared_ptr<FdStrippedAggPlan> pruned;
};

inline std::shared_ptr<const PrebuiltFdStrippedAggPlan>
GetPrebuiltFdStrippedAggPlan(const PhysicalNodePlan &plan) {
    return std::static_pointer_cast<const PrebuiltFdStrippedAggPlan>(
        plan.prebuilt_fd_stripped_plan);
}

inline void SetPrebuiltFdStrippedAggPlan(PhysicalNodePlan &plan,
                                         std::shared_ptr<PrebuiltFdStrippedAggPlan> payload) {
    plan.prebuilt_fd_stripped_plan = std::static_pointer_cast<void>(std::move(payload));
}

// ---------------------------------------------------------------------------
// 2. Constant-String CASE Enum-Key & Compressed-String CASE Rewriter
// ---------------------------------------------------------------------------

struct CaseEnumKeyDict {
    bool active;
    std::vector<std::string> dict_vals;
    LogicalType orig_type;
    CaseEnumKeyDict() : active(false), orig_type(LogicalType::VARCHAR) {}
};

bool TryRewriteVarcharCaseToInt32Enum(const Expression &expr,
                                      unique_ptr<Expression> &rewritten_out,
                                      std::vector<std::string> &dict_vals_out);

bool TryFoldCompressedStringCase(ClientContext &context, const Expression &expr,
                                 unique_ptr<Expression> &rewritten_out);

bool TryBuildCaseEnumRewrittenAggNode(const ExecNode &node, bool has_precomputed_input,
                                      ExecNode &rewritten_agg_out,
                                      std::vector<CaseEnumKeyDict> &key_dicts_out,
                                      ClientContext *context_or_null = nullptr);

struct PrebuiltCaseEnumAggPlan {
    ExecNode rewritten_agg;
    std::vector<CaseEnumKeyDict> key_dicts;
    bool requires_uncomputed_child;
    std::shared_ptr<PrebuiltCaseEnumAggPlan> direct_only_for_precomp;

    PrebuiltCaseEnumAggPlan() : requires_uncomputed_child(false) {}
};

inline std::shared_ptr<const PrebuiltCaseEnumAggPlan>
GetPrebuiltCaseEnumAggPlan(const PhysicalNodePlan &plan) {
    return std::static_pointer_cast<const PrebuiltCaseEnumAggPlan>(plan.prebuilt_case_enum_plan);
}

inline void SetPrebuiltCaseEnumAggPlan(PhysicalNodePlan &plan,
                                       std::shared_ptr<PrebuiltCaseEnumAggPlan> payload) {
    plan.prebuilt_case_enum_plan = std::static_pointer_cast<void>(std::move(payload));
}

// ---------------------------------------------------------------------------
// 3. Conditional Zero-Literal VARCHAR CASE & Composite COUNT(DISTINCT) Matchers
// ---------------------------------------------------------------------------

struct CondCaseKeyMatch {
    bool active;
    const Expression *when_expr;
    size_t src_slot;
    bool col_on_then;
    bool lit_is_null;

    CondCaseKeyMatch()
        : active(false), when_expr(nullptr), src_slot(0u), col_on_then(true), lit_is_null(false) {}
};

struct FusedCondCaseAggPlan {
    std::vector<CondCaseKeyMatch> case_specs;
    std::vector<std::vector<uint8_t>> proj_needed;
    std::vector<uint8_t> direct_needed;
};

bool TryPeelCondCaseScanChain(const ExecNode &agg_node,
                              std::vector<const ExecNode *> &proj_chain_out,
                              const ExecNode *&extra_filter_out,
                              const ExecNode *&scan_node_out);

bool TryAnalyzeFusedCondCaseAggPlan(const ExecNode &agg_node,
                                    const std::vector<const ExecNode *> &proj_chain,
                                    const vector<ColumnBinding> &final_bindings,
                                    const std::vector<LogicalType> &final_col_types,
                                    const std::vector<uint8_t> &final_col_is_varchar_store,
                                    FusedCondCaseAggPlan &plan_out);

struct CompositeSiblingAggSpec {
    int32_t s1_op;
    int32_t s2_op;
    bool has_value_child;
    bool cast_decimal_to_f64;
    const Expression *value_expr;
    LogicalType s1_type;
    TenzzaDType s1_dtype;
    LogicalType s2_type;
    TenzzaDType s2_dtype;

    CompositeSiblingAggSpec()
        : s1_op(TENZZA_AGG_OP_COUNT_STAR), s2_op(TENZZA_AGG_OP_SUM_I128),
          has_value_child(false), cast_decimal_to_f64(false), value_expr(nullptr),
          s1_type(LogicalType::BIGINT), s1_dtype(TENZZA_DTYPE_I64),
          s2_type(LogicalType::HUGEINT), s2_dtype(TENZZA_DTYPE_I128) {}
};

enum class CompositeCountDistinctMode : uint8_t {
    UngroupedSingleStage = 0u,
    PackedTwoFieldSinglePass = 1u,
    TwoStageRollup = 2u,
    NormalizedDenseIdSinglePass = 3u,
};

struct CompositeCountDistinctPlan {
    CompositeCountDistinctMode mode;
    const ExecNode *peeled_proj;
    size_t comp_idx;
    size_t comp_proj_slot;
    bool skip_comp_proj_slot;
    std::vector<const Expression *> comp_fields;
    std::vector<size_t> normalized_comp_indices;
    const Expression *comp_filter;
    bool comp_via_proj;
    bool eval_struct_expr;
    bool requires_active_rows;
    bool has_temporal_group_key;
    bool has_temporal_comp_field;
    bool requires_key_normalization;
    uint8_t pack_bits0;
    uint8_t pack_bits1;
    bool pack_with_null_bits;
    std::vector<uint8_t> agg_zero_on_empty;
    std::vector<CompositeSiblingAggSpec> sibling_specs;

    CompositeCountDistinctPlan()
        : mode(CompositeCountDistinctMode::UngroupedSingleStage),
          peeled_proj(nullptr), comp_idx(0u), comp_proj_slot(0u),
          skip_comp_proj_slot(false), comp_filter(nullptr), comp_via_proj(false),
          eval_struct_expr(false), requires_active_rows(false),
          has_temporal_group_key(false), has_temporal_comp_field(false),
          requires_key_normalization(false), pack_bits0(0u), pack_bits1(0u),
          pack_with_null_bits(true) {}
};

struct PrebuiltCompositeCountDistinctPlan {
    std::shared_ptr<CompositeCountDistinctPlan> direct;
    std::shared_ptr<CompositeCountDistinctPlan> precomputed;
    // Explicitly pre-bound ordinary dispatch used when caller provides
    // override_opts/capture or precomputed input without a precomputed composite form.
    AggDispatchKind ordinary_dispatch;

    PrebuiltCompositeCountDistinctPlan()
        : ordinary_dispatch(AggDispatchKind::StandardAgg) {}
};

inline std::shared_ptr<const PrebuiltCompositeCountDistinctPlan>
GetPrebuiltCompositeCountDistinctPlan(const PhysicalNodePlan &plan) {
    return std::static_pointer_cast<const PrebuiltCompositeCountDistinctPlan>(
        plan.prebuilt_composite_distinct_plan);
}

inline void SetPrebuiltCompositeCountDistinctPlan(
    PhysicalNodePlan &plan, std::shared_ptr<PrebuiltCompositeCountDistinctPlan> payload) {
    plan.prebuilt_composite_distinct_plan =
        std::static_pointer_cast<const void>(std::move(payload));
}

bool TryMatchCompositeCountDistinctAggPlan(const ExecNode &node, bool has_precomputed_input,
                                           CompositeCountDistinctPlan &plan_out);

std::shared_ptr<PrebuiltCompositeCountDistinctPlan>
BuildPrebuiltCompositeCountDistinctPlan(const ExecNode &node);

// Shape-only mandatory binding for aggregates requiring temporal physical key
// normalization (e.g., temporal COUNT(DISTINCT tuple) fields or unnormalized
// temporal group keys), active even when optional post-optimization is disabled.
std::shared_ptr<PrebuiltCompositeCountDistinctPlan>
BuildMandatoryCompositeCountDistinctPlan(const ExecNode &node);

// Validates whether a non-empty `forced_variant` can honestly execute alongside a
// mandatory temporal key-normalization composite plan under `tier`. Returns false
// and fills `ineligible_reason_out` with `INELIGIBLE_FORCED_VARIANT: ...` otherwise.
bool IsForcedVariantCompatibleWithMandatoryComposite(
    const ExecNode &node, const CompositeCountDistinctPlan &plan, ExecutionTier tier,
    const std::string &forced_variant, std::string *ineligible_reason_out = nullptr);

// ---------------------------------------------------------------------------
// 4. Plan-Time Expression Validators (STRFTIME, REGEXP, SPLIT_PART, INTERVAL)
// ---------------------------------------------------------------------------

bool IsSplitPartCoalescePattern(const Expression &expr, const Expression **src_out,
                                const Expression **delim_out, const Expression **idx_out);

bool ValidateExtendedStrftimeFormat(const std::string &fmt, std::string &fail_reason);

bool ValidateExtendedRegexpPatternAndOptions(const std::string &pat, const std::string &opts,
                                             std::string &fail_reason);

bool IsSupportedConstantIntervalExpr(const Expression &expr);

bool ExtractRegexpReplaceConstArgs(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                   bool throw_nb, std::string &pat, std::string &rew,
                                   std::string &opts, bool &null_res);

bool PlanLiteralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat,
                              std::string &rew, uint8_t &mode, bool &nr);

bool PlanGeneralRegexpReplace(const BoundFunctionExpression &fn, std::string &pat,
                              std::string &rew, std::string &opts, bool &nr);

bool CanEvalLiteralRegexpReplace(const BoundFunctionExpression &fn);

// ---------------------------------------------------------------------------
// 5. Pure Static Constant & Direct-Predicate AST Extractors (ZT-02)
// ---------------------------------------------------------------------------

// Extracts a constant or foldable INT64 value (unwrapping non-try integral casts).
// When `client_opt` is non-null, also folds scalar non-volatile foldable subexpressions.
bool ExtractConstInt64Value(const Expression &expr, bool &is_null, int64_t &out_val,
                            ClientContext *client_opt = nullptr);

// Extracts a constant or foldable VARCHAR value (or NULL).
// When `client_opt` is non-null, also folds scalar non-volatile foldable subexpressions.
bool ExtractConstVarcharValue(const Expression &expr, bool &is_null, std::string &out_str,
                              ClientContext *client_opt = nullptr);

// Pure planner-side direct masked string predicate extractor (SC-12: zero DeviceTable dependency).
bool ExtractDirectStringPredOp(const Expression &expr,
                               const std::vector<LogicalType> &input_types,
                               const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                               size_t &slot_out, LoweredStringOp &op_out,
                               const std::vector<uint8_t> *is_host_source_opt = nullptr);

// Returns true iff casting `src -> dst` is strictly lossless widening.
bool IsLosslessWideningCastType(const LogicalType &src, const LogicalType &dst,
                                bool int_only = false);

// Extracts the underlying fixed-width (non-VARCHAR) column LogicalType through up to 4
// non-try casts (optionally requiring lossless integer widening).
bool ExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out,
                               bool require_safe_widening = false);

} // namespace tenzza
} // namespace duckdb
