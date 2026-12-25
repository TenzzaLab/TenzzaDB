// SPDX-License-Identifier: Apache-2.0
// Unified table-driven dynamic GPU scalar/string/temporal dispatcher,
// per-execution active-mask & masked-try scopes (atomic+mutex registry),
// compiled scalar extension entrypoints, and shared filter/conjunction helpers.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/operators/fused_stage_op.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace duckdb {

class BoundFunctionExpression;
class ClientContext;
class Expression;

namespace tenzza {
namespace dyn_dispatch {

// ---------------------------------------------------------------------------
// 1. Per-ExecRuntimeState Active Filter Mask & Masked-Try Host Scope Guards
//    (atomic+mutex registry; lock-free fast-path when inactive).
// ---------------------------------------------------------------------------

const DeviceTable *PushActiveFilterMask(const ExecRuntimeState &state, const DeviceTable &tbl);
void PopActiveFilterMask(const ExecRuntimeState &state, const DeviceTable *prev);
const DeviceTable *GetActiveFilterMaskTable(const ExecRuntimeState &state);

class ScopedActiveFilterMaskGuard {
public:
    ScopedActiveFilterMaskGuard(const ExecRuntimeState &state, const DeviceTable &tbl)
        : state_(state), prev_(nullptr), active_(false) {
        if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
            prev_ = PushActiveFilterMask(state_, tbl);
            active_ = true;
        }
    }
    ~ScopedActiveFilterMaskGuard() {
        if (active_) PopActiveFilterMask(state_, prev_);
    }

private:
    const ExecRuntimeState &state_;
    const DeviceTable *prev_;
    bool active_;
    ScopedActiveFilterMaskGuard(const ScopedActiveFilterMaskGuard &);
    ScopedActiveFilterMaskGuard &operator=(const ScopedActiveFilterMaskGuard &);
};

void EnterAllowedMaskedTryHostScope(const ExecRuntimeState &state);
void LeaveAllowedMaskedTryHostScope(const ExecRuntimeState &state);
bool IsInsideAllowedMaskedTryHostScope(const ExecRuntimeState &state);

class ScopedAllowMaskedTryHostGuard {
public:
    ScopedAllowMaskedTryHostGuard(const ExecRuntimeState &state, bool enable)
        : state_(state), active_(enable) {
        if (active_) EnterAllowedMaskedTryHostScope(state_);
    }
    ~ScopedAllowMaskedTryHostGuard() {
        if (active_) LeaveAllowedMaskedTryHostScope(state_);
    }

private:
    const ExecRuntimeState &state_;
    bool active_;
    ScopedAllowMaskedTryHostGuard(const ScopedAllowMaskedTryHostGuard &);
    ScopedAllowMaskedTryHostGuard &operator=(const ScopedAllowMaskedTryHostGuard &);
};

// ---------------------------------------------------------------------------
// 2. Unified Dynamic GPU Op Runner & Table-Driven DynScalarOpSpec Dispatcher
// ---------------------------------------------------------------------------

bool IsDynamicIntArgType(const LogicalType &t);
bool IsIntOrHugeIntLogicalType(LogicalTypeId id);
void MapDynInvalidArgOrThrow(int32_t rc, const TenzzaColumnView &view);

bool TryRunDynOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t mode,
                      const std::vector<const DeviceColumn *> &arg_cols,
                      const char *h_sep_or_null, uint32_t sep_len, const LogicalType &out_ltype,
                      TenzzaDType out_dtype, const char *variant_tag, DeviceColumn &out_col,
                      bool allow_store_ref_retry = true, uint64_t dst_reserved_m2_init = 0ULL);

enum DynArgKind : uint8_t {
    DYN_ARG_NONE = 0,
    DYN_ARG_VARCHAR,
    DYN_ARG_VARCHAR_OR_BLOB,
    DYN_ARG_BLOB,
    DYN_ARG_DYN_INT,
    DYN_ARG_INT_ANY,
    DYN_ARG_INT_OR_HUGE,
    DYN_ARG_UINT_OR_HUGE,
    DYN_ARG_INT_NO_HUGE,
    DYN_ARG_F64,
    DYN_ARG_FLOAT_OR_F64,
    DYN_ARG_SAME_AS_RET,
    DYN_ARG_ANY_TO_F64,
    DYN_ARG_SIGN_ANY,
    DYN_ARG_TEMPORAL_FINITE,
    DYN_ARG_ANY_PASSTHROUGH,
    DYN_ARG_INT_TO_I32_OR_I64
};

enum DynRetKind : uint8_t {
    DYN_RET_VARCHAR = 0,
    DYN_RET_BLOB,
    DYN_RET_BOOL,
    DYN_RET_I8,
    DYN_RET_I32,
    DYN_RET_I64_CAST_INT,
    DYN_RET_U64,
    DYN_RET_U128,
    DYN_RET_I128,
    DYN_RET_F64,
    DYN_RET_FLOAT_OR_F64,
    DYN_RET_TIME,
    DYN_RET_TS_NS,
    DYN_RET_TS_TZ,
    DYN_RET_INT_NO_HUGE_I64,
    DYN_RET_ROUND_DYN_TYPE
};

enum DynSubOpKind : uint8_t {
    DYN_SUBOP_CONST = 0,
    DYN_SUBOP_UHUGE_FLAG_0_1,
    DYN_SUBOP_UHUGE_FLAG_1_2,
    DYN_SUBOP_PARAM0_UHUGE_0_1,
    DYN_SUBOP_ROUND_DYN
};

enum DynSpecFlags : uint8_t {
    DYN_FLAG_NONE = 0u,
    DYN_FLAG_NULL_SC = 1u,
    DYN_FLAG_COERCE_ARGS_I64 = 2u,
    DYN_FLAG_COERCE_ARG1_I32 = 4u,
    DYN_FLAG_COERCE_LAST_F64 = 8u
};

struct DynScalarOpSpec {
    const char *name;
    uint8_t min_args;
    uint8_t max_args;
    uint8_t mode;
    uint8_t ret_kind;
    uint8_t arg_kinds[3];
    uint8_t sub_op_kind;
    uint32_t sub_op;
    uint8_t flags;
    const char *variant_tag;
};

bool TryDispatchDynScalarOpTableOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const BoundFunctionExpression &fn, const std::string &lname,
                                      ExprLoweringSite site, const DynScalarOpSpec *table,
                                      size_t count, DeviceColumn &out_col);

// ---------------------------------------------------------------------------
// 3. Compiled Scalar, String, Temporal, Cast & Regex Extension Entrypoints
//    (implemented in expr_eval_scalar_ext.cpp)
// ---------------------------------------------------------------------------

bool TryQueryFixedSessionTz(ClientContext &client, int32_t &offset_min_out, uint8_t &tz_id_out,
                            std::string &tz_name_out);
bool RunTzdbZoneEvalOnGpu(ExecRuntimeState &state, const DeviceColumn &src, int32_t op_kind,
                          const std::string &zone, const LogicalType &out_type,
                          DeviceColumn &out_col, int32_t date_part = 0,
                          bool throw_on_err = false);

bool TryEvalUnicodeCase2PassMaskedOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const DeviceColumn &src_col, bool to_upper,
                                        const LogicalType &out_ltype, DeviceColumn &out_col);

bool TryEvalCastOrTryCastVarcharOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const DeviceColumn &src_col, const LogicalType &target_type,
                                      bool try_cast, DeviceColumn &out_col);
bool TryEvalExtendedCastOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const DeviceColumn &src, const LogicalType &dst_type, bool try_cast,
                              DeviceColumn &out_col);

bool TryRunSingleStrftimeOnGpu(ExecRuntimeState &state, const DeviceColumn &temporal_in,
                               const std::string &fmt_str, const LogicalType &out_ltype,
                               DeviceColumn &out_col);
bool TryEvalDynamicStrftimeOnGpu(ExecRuntimeState &state, const DeviceColumn &temporal_col,
                                 const DeviceColumn &fmt_col, const LogicalType &out_ltype,
                                 DeviceColumn &out_col);

bool TryRunUniRegexOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t op_mode,
                         uint8_t sub_op, uint8_t group_idx, const std::string &pat,
                         const std::string &opts, const std::string &rew,
                         const DeviceColumn &src_col, const DeviceColumn *idx_col_or_null,
                         const LogicalType &out_ltype, TenzzaDType out_dtype,
                         const char *variant_tag, DeviceColumn &out_col);
bool TryEvalUniRegexFallbackOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const BoundFunctionExpression &fn, ExprLoweringSite site,
                                  DeviceColumn &out_col);

bool TryEvalIntervalExtractAllUnitsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         const std::string &lname, ExprLoweringSite site,
                                         DeviceColumn &out_col);
bool TryEvalPreKeyEncodedScalarExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                        const BoundFunctionExpression &fn,
                                        const std::string &lname, ExprLoweringSite site,
                                        DeviceColumn &out_col);
bool TryEvalPostKeyEncodedScalarExtOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const BoundFunctionExpression &fn,
                                         const std::string &lname, ExprLoweringSite site,
                                         DeviceColumn &out_col);

// Shared DuckDB host slab evaluator (implemented in expr_eval_vm.cpp; shared with try_op).
DeviceColumn ExecuteHostExprSlabsOnDuckDb(ExecRuntimeState &state, const Expression &leaf_expr,
                                          const std::vector<const DeviceColumn *> &child_cols,
                                          const std::vector<LogicalType> &child_types,
                                          uint64_t total_rows, bool throw_only_repro = false);

// ---------------------------------------------------------------------------
// 4. Shared Filter & Conjunction Predicate Helpers (implemented in expr_eval_conjunction.cpp)
// ---------------------------------------------------------------------------

bool IsLowCardFlagTypeId(LogicalTypeId tid);
bool IsTrivialFlagScalarConst(const Expression &expr);
bool IsNonNullBoundConst(const Expression &expr);
bool IsLosslessWideningCast(const LogicalType &src, const LogicalType &dst, bool int_only = false);
bool TryExtractSimpleFixedColType(const Expression &expr, LogicalType &col_type_out,
                                  bool require_safe_widening = false);
bool ExprTouchesVarcharType(const Expression &expr);
void ClassifyFixedPredTierAndRank(const Expression &expr, bool require_safe_widening, int &tier_out,
                                  int &sub_rank_out);
DeviceTable MakeMaskedTableViewOnGpu(const DeviceTable &input, DeviceColumn &bool_mask,
                                     int32_t device_id);
void RemapRowIdsOnGpu(ExecRuntimeState &state, DeviceBuffer &cur_ids, uint64_t &cur_surv,
                      const DeviceBuffer &d_sub_ids, uint64_t next_surv, const char *err_ctx);
void SelectNonzeroAndRemapRowIdsOnGpu(ExecRuntimeState &state, DeviceBuffer &cur_ids,
                                      uint64_t &cur_surv, const uint8_t *d_bool_or_null,
                                      const uint64_t *d_valid_or_null, const char *sel_ctx,
                                      const char *map_ctx);

} // namespace dyn_dispatch
} // namespace tenzza
} // namespace duckdb
