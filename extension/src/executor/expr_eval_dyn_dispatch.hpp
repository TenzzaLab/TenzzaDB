// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Format plan and integer conversion changes: MITNAR-1.0, TenzzaLab 2026.
// Unified table-driven dynamic GPU scalar/string/temporal dispatcher,
// active-mask & masked-try scopes, and shared filter/conjunction helpers.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "plan/dynamic_scalar_specs.hpp"
#include "plan/expr_exec_plan.hpp"
#include "planner/expr_compiler/physical_expr_planner.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {
class BoundComparisonExpression;
class BoundFunctionExpression;
class ClientContext;
class Expression;

namespace tenzza {

namespace expr_eval_detail {
bool EvalDynamicLikeOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &);
bool EvalDynamicSplitPartOnGpu(ExecRuntimeState &, const DeviceTable &, const Expression &, const Expression &, const Expression &, const LogicalType &, bool, ExprLoweringSite, DeviceColumn &);
bool EvalDynamicReplaceOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, ExprLoweringSite, DeviceColumn &);
bool EvalDynamicScalarFuncOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &);
bool EvalTsDiffExtractOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &);
bool EvalTsDiffIntervalCmpOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundComparisonExpression &, ExprLoweringSite, DeviceColumn &);
bool EvalSimilarToOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
} // namespace expr_eval_detail

namespace dyn_dispatch {

// 1. Per-ExecRuntimeState Active Filter Mask & Masked-Try Host Scope Guards
const DeviceTable *PushActiveFilterMask(const ExecRuntimeState &state, const DeviceTable &tbl);
void PopActiveFilterMask(const ExecRuntimeState &state, const DeviceTable *prev);
const DeviceTable *GetActiveFilterMaskTable(const ExecRuntimeState &state);

class ScopedActiveFilterMaskGuard {
    const ExecRuntimeState &state_;
    const DeviceTable *prev_;
    bool active_;
public:
    ScopedActiveFilterMaskGuard(const ExecRuntimeState &s, const DeviceTable &t)
        : state_(s), prev_(nullptr), active_(false) {
        if (t.has_filter_bitmask && !t.filter_bitmask.Empty()) { prev_ = PushActiveFilterMask(state_, t); active_ = true; }
    }
    ~ScopedActiveFilterMaskGuard() { if (active_) PopActiveFilterMask(state_, prev_); }
    ScopedActiveFilterMaskGuard(const ScopedActiveFilterMaskGuard &) = delete;
    ScopedActiveFilterMaskGuard &operator=(const ScopedActiveFilterMaskGuard &) = delete;
};

bool SwapMaskedTryScope(const ExecRuntimeState &state, bool enabled);
bool IsInsideAllowedMaskedTryHostScope(const ExecRuntimeState &state);

class ScopedAllowMaskedTryHostGuard {
    const ExecRuntimeState &state;
    bool entered;
public:
    ScopedAllowMaskedTryHostGuard(const ExecRuntimeState &s, bool enable)
        : state(s), entered(enable && !SwapMaskedTryScope(s, true)) {}
    ~ScopedAllowMaskedTryHostGuard() { if (entered) SwapMaskedTryScope(state, false); }
    ScopedAllowMaskedTryHostGuard(const ScopedAllowMaskedTryHostGuard &) = delete;
    ScopedAllowMaskedTryHostGuard &operator=(const ScopedAllowMaskedTryHostGuard &) = delete;
};

// 2. PhysicalExprPlan Lookup & Unified Dynamic GPU Op Runner
inline const CompiledExprNode *ResolveCompiledExprNode(const ExecRuntimeState &state, const Expression &expr,
                                                       const CompiledExprNode *compiled_opt = nullptr) {
    if (compiled_opt != nullptr) return compiled_opt;
    return (state.active_node_plan && state.active_node_plan->expr_plan)
               ? FindCompiledExpr(*state.active_node_plan->expr_plan, &expr) : nullptr;
}
inline bool IsDynamicIntArgType(const LogicalType &t) { return IsDynScalarIntArgType(t); }
inline bool IsIntOrHugeIntLogicalType(LogicalTypeId id) { return IsDynScalarIntOrHugeTypeId(id); }
void MapDynInvalidArgOrThrow(int32_t rc, const TenzzaColumnView &view);

bool ExecDynOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t mode,
                    const std::vector<const DeviceColumn *> &arg_cols, const char *h_sep_or_null,
                    uint32_t sep_len, const LogicalType &out_ltype, TenzzaDType out_dtype,
                    const char *variant_tag, DeviceColumn &out_col,
                    bool allow_store_ref_retry = true, uint64_t dst_reserved_m2_init = 0ULL);
bool DispatchDynScalarOpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const BoundFunctionExpression &fn, const std::string &lname,
                              ExprLoweringSite site, bool post_key, DeviceColumn &out_col,
                              const CompiledExprNode *compiled_opt = nullptr, bool try_temporal = false);

// 3. Deterministic Scalar, String, Temporal, Cast & Regex Extension Entrypoints
bool EvalNullableTemporalOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, ExprLoweringSite, DeviceColumn &);
bool QueryFixedSessionTz(ClientContext &, int32_t &, uint8_t &, std::string &);
bool RunTzdbZoneEvalOnGpu(ExecRuntimeState &, const DeviceColumn &, int32_t, const std::string &, const LogicalType &, DeviceColumn &, int32_t = 0, bool = false);
bool EvalUnicodeCase2PassMaskedOnGpu(ExecRuntimeState &, const DeviceTable &, const DeviceColumn &, bool, const LogicalType &, DeviceColumn &);
bool EvalCastOrTryCastVarcharOnGpu(ExecRuntimeState &, const DeviceTable &, const DeviceColumn &, const LogicalType &, bool, DeviceColumn &);
bool EvalExtendedCastOnGpu(ExecRuntimeState &, const DeviceTable &, const DeviceColumn &, const LogicalType &, bool, DeviceColumn &);
bool EvalSingleStrftimeOnGpu(ExecRuntimeState &, const DeviceColumn &, const std::string &, const LogicalType &, DeviceColumn &);
bool EvalDynamicStrftimeOnGpu(ExecRuntimeState &, const DeviceColumn &, const DeviceColumn &, const LogicalType &, DeviceColumn &);
bool EvalRegexUnicodeOnGpu(ExecRuntimeState &, const DeviceTable &, uint8_t, uint8_t, uint8_t, const std::string &, const std::string &, const std::string &, const DeviceColumn &, const DeviceColumn *, const LogicalType &, TenzzaDType, const char *, DeviceColumn &);
bool EvalRegexUnicodeExprOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
bool EvalRegexReplaceOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
bool EvalDynamicStringOpOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
bool EvalIntervalExtractAllUnitsOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &);
bool EvalStringSimilarityOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
bool EvalStripAccentsOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
bool EvalPrintfFormatOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const CompiledExprNode &, ExprLoweringSite, DeviceColumn &);
bool EvalPreKeyEncodedScalarExtOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);
bool EvalPostKeyEncodedScalarExtOnGpu(ExecRuntimeState &, const DeviceTable &, const BoundFunctionExpression &, const std::string &, ExprLoweringSite, DeviceColumn &, const CompiledExprNode * = nullptr);

// Shared DuckDB host slab evaluator (implemented in expr_eval_vm.cpp; shared with try_op).
DeviceColumn ExecuteHostExprSlabsOnDuckDb(ExecRuntimeState &state, const Expression &leaf_expr,
                                          const std::vector<const DeviceColumn *> &child_cols,
                                          const std::vector<LogicalType> &child_types,
                                          uint64_t total_rows, bool throw_only_repro = false);

// 4. Shared Filter & Conjunction Predicate Helpers (implemented in expr_eval_conjunction.cpp)
bool IsLowCardFlagTypeId(LogicalTypeId tid);
bool IsTrivialFlagScalarConst(const Expression &expr);
bool IsNonNullBoundConst(const Expression &expr);
bool IsLosslessWideningCast(const LogicalType &src, const LogicalType &dst, bool int_only = false);
bool ExprTouchesVarcharType(const Expression &expr);
void ClassifyFixedPredTierAndRank(const Expression &expr, bool require_safe_widening, int &tier_out, int &sub_rank_out);
DeviceTable MakeMaskedTableViewOnGpu(const DeviceTable &input, DeviceColumn &bool_mask, int32_t device_id);
void RemapRowIdsOnGpu(ExecRuntimeState &state, DeviceBuffer &cur_ids, uint64_t &cur_surv,
                      const DeviceBuffer &d_sub_ids, uint64_t next_surv, const char *err_ctx);
void SelectNonzeroAndRemapRowIdsOnGpu(ExecRuntimeState &state, DeviceBuffer &cur_ids, uint64_t &cur_surv,
                                      const uint8_t *d_bool_or_null, const uint64_t *d_valid_or_null,
                                      const char *sel_ctx, const char *map_ctx);

} // namespace dyn_dispatch
} // namespace tenzza
} // namespace duckdb
