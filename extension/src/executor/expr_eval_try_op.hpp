// SPDX-License-Identifier: Apache-2.0
// Interval cast diagnostics are licensed under LicenseRef-MITNAR-1.0.
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Temporal TRY routing changes are licensed under LicenseRef-MITNAR-1.0.
// Deterministic native GPU evaluator for DuckDB 1.3.0 SQL TRY(...)
// (`BoundOperatorExpression::OPERATOR_TRY`). Consumes the pre-bound
// `CompiledSqlTryPlan` stamped once by planner/ (explicit execution mode,
// error-isolation strategy, input bindings, and masked-host authorization).
// Strict -std=c++11; zero capability classification, zero AST rewriting,
// zero speculative lowering/probing, zero Try* helpers.
#pragma once

#include "../../../engine/common/try_evaluation.hpp"
#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_agg_ext.hpp"
#include "plan/expr_cast_policy.hpp"
#include "plan/expr_exec_plan.hpp"
#include "planner/expr_program_lowerer.hpp"

#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"

#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace expr_eval_detail {
bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                     DeviceBuffer &owned_ids, const uint32_t *&ids_ptr,
                                     uint64_t &surviving_out);
DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &compacted,
                                               const DeviceBuffer &filter_bitmask,
                                               uint64_t total_rows);
} // namespace expr_eval_detail

namespace sql_try_op_detail {

inline bool IsSqlTryCatchableExecutionError(const std::exception &ex) {
    ErrorData err(ex);
    return Exception::IsExecutionError(err.Type());
}

// Single SQL TRY execution-error boundary (catches only DuckDB SQL execution
// errors; static contract InternalException / NotImplementedException always
// propagate untouched).
template <typename EvalFn>
inline bool RunSqlTryCatchable(EvalFn &&fn) {
    try {
        fn();
        return true;
    } catch (const std::exception &ex) {
        if (!IsSqlTryCatchableExecutionError(ex)) throw;
        return false;
    }
}

inline void ResolveSqlTryInputSlots(const CompiledSqlTryPlan &try_plan, const DeviceTable &input,
                                    std::vector<size_t> &input_slots_out,
                                    std::vector<uint8_t> &col_needed_out) {
    input_slots_out.assign(try_plan.inputs.size(), 0u);
    col_needed_out.assign(input.columns.size(), 0u);
    for (size_t i = 0u; i < try_plan.inputs.size(); ++i) {
        const SqlTryInputBinding &in_ref = try_plan.inputs[i];
        idx_t ci = 0;
        if (in_ref.is_bound_ref) {
            ci = in_ref.ref_index;
            if (ci >= input.columns.size()) {
                throw InternalException(
                    "[OWNER:PLANNER_LOWER] OPERATOR_TRY positional reference index out of range");
            }
        } else if (!input.FindColumnByBinding(in_ref.binding, ci) || ci >= input.columns.size()) {
            throw InternalException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY unresolved input column binding");
        }
        const size_t slot = static_cast<size_t>(ci);
        input_slots_out[i] = slot;
        col_needed_out[slot] = 1u;
    }
}

// Fails closed before any GPU or host evaluation if an active filter_bitmask
// is present but cannot be resolved to surviving row IDs (empty bitmask,
// >INT32_MAX row count, or missing primitives without valid cached row IDs).
inline void ValidateActiveFilterMaskOrThrow(const ExecRuntimeState &state,
                                            const DeviceTable &input) {
    if (!input.has_filter_bitmask) {
        return;
    }
    if (input.filter_bitmask.Empty()) {
        throw InternalException(
            "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY active filter_bitmask is empty");
    }
    if (input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw NotImplementedException(
            "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY active filter_bitmask exceeds 32-bit row index range");
    }
    const bool has_cached_ids =
        input.has_filter_surviving_count &&
        (input.filter_surviving_count == 0ULL ||
         (input.device_id == state.device_id && !input.filter_surviving_row_ids.Empty() &&
          input.filter_surviving_count <= input.row_count &&
          fused_stage_op::SaturatingMulU64(input.filter_surviving_count, sizeof(uint32_t)) <=
              input.filter_surviving_row_ids.SizeBytes()));
    if (!has_cached_ids) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.HasCorePrimitives() || papi.select_nonzero == nullptr) {
            throw InternalException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY missing primitives API to resolve active filter_bitmask");
        }
    }
}

// Compacts surviving active rows while preserving original column slot indices
// and ColumnBindings so unchanged compiled plans execute without AST rebinding.
// Fails closed if an active filter_bitmask is present and row ID resolution fails.
inline DeviceTable CompactSqlTryActiveTable(ExecRuntimeState &state, const DeviceTable &input,
                                            const std::vector<uint8_t> &col_needed,
                                            bool &compacted_by_mask_out,
                                            bool &empty_after_mask_out) {
    compacted_by_mask_out = false;
    empty_after_mask_out = false;
    if (input.has_filter_bitmask) {
        ValidateActiveFilterMaskOrThrow(state, input);
        DeviceBuffer owned_ids;
        const uint32_t *ids_ptr = nullptr;
        uint64_t surviving = input.row_count;
        if (!expr_eval_detail::ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr,
                                                               surviving) ||
            surviving > input.row_count || (surviving > 0ULL && ids_ptr == nullptr)) {
            throw InternalException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY failed to resolve active filter_bitmask row IDs");
        }
        if (surviving == 0ULL) {
            compacted_by_mask_out = true;
            empty_after_mask_out = true;
            return DeviceTable();
        }
        if (surviving < input.row_count) {
            compacted_by_mask_out = true;
            DeviceTable active = fused_stage_op::GatherCompactTableSubset(
                input, col_needed, reinterpret_cast<const int32_t *>(ids_ptr), surviving, false,
                state.device_id, &state);
            owned_ids.Reset();
            return active;
        }
        owned_ids.Reset();
    }
    DeviceTable active;
    active.row_count = input.row_count;
    active.device_id = state.device_id;
    active.bindings = input.bindings;
    active.columns.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        const DeviceColumn &col = input.columns[c];
        if (col_needed[c] != 0u) {
            active.columns.push_back(ShareColumn(col));
        } else {
            active.columns.push_back(
                AllocateDeviceColumn(col.logical_type, col.dtype, 0ULL, 0ULL, false, state.device_id));
        }
    }
    return active;
}

inline DeviceTable SliceSqlTryActiveTable(const DeviceTable &active, uint64_t lo, uint64_t len,
                                          int32_t device_id) {
    if (lo == 0ULL && len == active.row_count) {
        return ShareTable(active);
    }
    if (lo > active.row_count || len > active.row_count - lo ||
        lo + len > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw NotImplementedException(
            "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY row subdivision exceeds 32-bit row index range");
    }
    DeviceBuffer arange = MakeArangeI32OnGpu(static_cast<int64_t>(lo), len, device_id);
    return fused_stage_op::GatherTablePreservePruned(active, arange.As<int32_t>(), len, false,
                                                     device_id);
}

inline DeviceColumn EvalSqlTrySlab(ExecRuntimeState &state, const DeviceTable &tbl,
                                   const CompiledSqlTryPlan &try_plan,
                                   const std::vector<size_t> &input_slots) {
    if (!try_plan.allow_masked_host || !try_plan.host_op_expr) {
        throw InternalException(
            "[OWNER:PLAN_ADMIT] OPERATOR_TRY unauthorized host slab evaluation");
    }
    if (input_slots.size() != try_plan.inputs.size()) {
        throw InternalException(
            "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY host slab input slot count mismatch");
    }
    std::vector<const DeviceColumn *> cols;
    std::vector<LogicalType> types;
    cols.reserve(input_slots.size());
    types.reserve(input_slots.size());
    for (size_t k = 0u; k < input_slots.size(); ++k) {
        const size_t slot = input_slots[k];
        if (slot >= tbl.columns.size()) {
            throw InternalException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY host slab input slot out of range");
        }
        cols.push_back(&tbl.columns[slot]);
        types.push_back(tbl.columns[slot].logical_type);
    }
    state.stats.host_scalar_rows += tbl.row_count;
    return dyn_dispatch::ExecuteHostExprSlabsOnDuckDb(state, *try_plan.host_op_expr, cols, types,
                                                      tbl.row_count);
}

// Same-plan row subdivision down to individual failing rows. Never switches
// routes, expressions, or execution backend (zero GPU-to-host slab cutoffs).
template <typename EvalSliceFn>
inline DeviceColumn EvalSqlTryRangeBinarySplit(ExecRuntimeState &state,
                                               const DeviceTable &active_tbl,
                                               const LogicalType &target_type, uint64_t lo,
                                               uint64_t hi, bool root_already_failed,
                                               const EvalSliceFn &eval_slice) {
    const uint64_t len = hi - lo;
    if (len == 0ULL) {
        return MakeAllNullColumnOnGpu(target_type, 0ULL, state.device_id);
    }
    DeviceTable sub = SliceSqlTryActiveTable(active_tbl, lo, len, state.device_id);
    DeviceColumn gpu_res;
    if (!root_already_failed && RunSqlTryCatchable([&]() { gpu_res = eval_slice(sub); })) {
        return gpu_res;
    }
    if (len == 1ULL) {
        return MakeAllNullColumnOnGpu(target_type, 1ULL, state.device_id);
    }
    const uint64_t mid = lo + len / 2ULL;
    vector<LogicalType> one_type(1, target_type);
    vector<ColumnBinding> one_binding(1, ColumnBinding(0, 0));
    std::vector<DeviceTable> parts(2);
    for (size_t i = 0u; i < parts.size(); ++i) {
        auto &part = parts[i];
        part.device_id = state.device_id;
        part.bindings = one_binding;
        part.columns.push_back(EvalSqlTryRangeBinarySplit(
            state, active_tbl, target_type, i ? mid : lo, i ? hi : mid, false, eval_slice));
        part.row_count = part.columns[0].row_count;
    }
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, parts, one_type, one_binding);
    return std::move(merged.columns[0]);
}

template <typename EvalSliceFn>
inline DeviceColumn RunSqlTrySamePlan(ExecRuntimeState &state, const DeviceTable &input,
                                      const CompiledSqlTryPlan &try_plan,
                                      const LogicalType &target_type,
                                      const EvalSliceFn &eval_slice) {
    DeviceColumn fast_res;
    if (RunSqlTryCatchable([&]() { fast_res = eval_slice(input); })) {
        return fast_res;
    }

    // Real catchable SQL error occurred: compact active rows (failing closed if
    // mask resolution fails) and subdivide using the exact same pre-bound plan.
    std::vector<size_t> input_slots;
    std::vector<uint8_t> col_needed;
    ResolveSqlTryInputSlots(try_plan, input, input_slots, col_needed);
    bool compacted_by_mask = false;
    bool empty_after_mask = false;
    DeviceTable active = CompactSqlTryActiveTable(state, input, col_needed, compacted_by_mask,
                                                  empty_after_mask);
    if (empty_after_mask) {
        return MakeAllNullColumnOnGpu(target_type, input.row_count, state.device_id);
    }

    DeviceColumn active_res;
    switch (try_plan.error_isolation_mode) {
    case SqlTryErrorIsolationMode::ConstantNullOnError:
        active_res = MakeAllNullColumnOnGpu(target_type, active.row_count, state.device_id);
        break;
    case SqlTryErrorIsolationMode::BinarySplit:
        active_res = EvalSqlTryRangeBinarySplit(state, active, target_type, 0ULL,
                                                active.row_count, !compacted_by_mask, eval_slice);
        break;
    case SqlTryErrorIsolationMode::None:
    default:
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY invalid SqlTryErrorIsolationMode");
    }

    return compacted_by_mask
               ? expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
                     state, active_res, input.filter_bitmask, input.row_count)
               : std::move(active_res);
}

inline DeviceColumn EvalColNullTestOnGpu(ExecRuntimeState &state, const DeviceColumn &col,
                                         bool want_null) {
    if ((col.IsStoreRef() || col.IsTransientDict()) && col.dtype == TENZZA_DTYPE_VARCHAR) {
        LoweredStringOp sop;
        sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
        DeviceColumn len_col = expr_eval_detail::EvaluateStringOpOnGpu(state, sop, col);
        return expr_eval_detail::EvalUnaryVmOp(
            state, want_null ? TENZZA_EOP_IS_NULL : TENZZA_EOP_IS_NOT_NULL, len_col,
            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    }
    return expr_eval_detail::EvalUnaryVmOp(
        state, want_null ? TENZZA_EOP_IS_NULL : TENZZA_EOP_IS_NOT_NULL, col,
        LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
}

inline DeviceTable ShareTableForCheckedSlots(const DeviceTable &tbl, size_t extra_cols) {
    DeviceTable cur_table;
    cur_table.row_count = tbl.row_count;
    cur_table.device_id = tbl.device_id;
    cur_table.bindings = tbl.bindings;
    cur_table.columns.reserve(tbl.columns.size() + extra_cols);
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        cur_table.columns.push_back(ShareColumn(tbl.columns[c]));
    }
    if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
        cur_table.has_filter_bitmask = true;
        cur_table.filter_bitmask = tbl.filter_bitmask.Share();
        if (tbl.has_filter_surviving_count) {
            cur_table.has_filter_surviving_count = true;
            cur_table.filter_surviving_count = tbl.filter_surviving_count;
            if (!tbl.filter_surviving_row_ids.Empty()) {
                cur_table.filter_surviving_row_ids = tbl.filter_surviving_row_ids.Share();
            }
        }
    }
    return cur_table;
}

inline void EvalCheckedTextSlotOnGpu(ExecRuntimeState &state, DeviceTable &cur_table,
                                     const CheckedTextCastSlot &slot, ExprLoweringSite site,
                                     DeviceColumn &all_ok, bool &has_all_ok) {
    if (slot.cast_kind == CheckedTextCastKind::None || !slot.source_expr ||
        !slot.compiled_source || slot.compiled_source->source_expr != slot.source_expr.get()) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedText missing compiled cast slot");
    }

    // 1. Evaluate optional per-slot active guards for lazy SQL branches.
    bool has_slot_guard = false;
    DeviceColumn slot_guard;
    bool has_guards_ok = false;
    DeviceColumn guards_ok;
    for (size_t g = 0u; g < slot.guards.size(); ++g) {
        const CheckedTextGuardTerm &term = slot.guards[g];
        if (!term.expr || !term.compiled_expr ||
            term.compiled_expr->source_expr != term.expr.get()) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedText missing compiled guard term");
        }
        DeviceColumn term_ok;
        if (term.expr->return_type.id() == LogicalTypeId::SQLNULL) {
            const bool val = (term.kind != CheckedTextGuardKind::IsTrue);
            term_ok = MakeConstantColumnOnGpu(Value::BOOLEAN(val), LogicalType::BOOLEAN,
                                              cur_table.row_count, state.device_id);
        } else if (term.vm_null_on_error_prog) {
            DeviceColumn vm_out;
            if (!expr_eval_detail::ExecuteLoweredProgramOnGpu(
                    state, cur_table, *term.vm_null_on_error_prog, LogicalType::BOOLEAN, vm_out)) {
                throw InternalException(
                    "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedText guard VM program rejected");
            }
            if (vm_out.has_nulls) {
                DeviceColumn guard_ok = expr_eval_detail::EvalUnaryVmOp(
                    state, TENZZA_EOP_IS_NOT_NULL, vm_out, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                if (has_slot_guard) {
                    guard_ok = expr_eval_detail::EvalBinaryVmOp(
                        state, TENZZA_EOP_OR,
                        expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_NOT, slot_guard,
                                                        LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                        guard_ok, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                }
                guards_ok = has_guards_ok
                                ? expr_eval_detail::EvalBinaryVmOp(
                                      state, TENZZA_EOP_AND, guards_ok, guard_ok,
                                      LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
                                : std::move(guard_ok);
                has_guards_ok = true;
                term_ok = expr_eval_detail::EvalUnaryVmOp(
                    state, TENZZA_EOP_IS_TRUE, vm_out, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            } else {
                term_ok = std::move(vm_out);
            }
        } else {
            const ExprLoweringSite gsite =
                (term.kind == CheckedTextGuardKind::IsNull) ? site : ExprLoweringSite::WHERE_FILTER;
            DeviceColumn gcol;
            if (term.needs_active_rows && (has_slot_guard || cur_table.has_filter_bitmask)) {
                DeviceColumn sel = has_slot_guard
                                       ? ShareColumn(slot_guard)
                                       : MakeConstantColumnOnGpu(Value::BOOLEAN(true),
                                                                 LogicalType::BOOLEAN,
                                                                 cur_table.row_count,
                                                                 state.device_id);
                gcol = expr_eval_detail::EvaluateSelectedBranch(
                    state, cur_table, *term.expr, sel, term.expr->return_type, gsite,
                    term.compiled_expr.get());
            } else {
                gcol = EvaluateExprOnGpu(state, cur_table, *term.expr, gsite,
                                         term.compiled_expr.get());
            }
            if (term.kind == CheckedTextGuardKind::IsNull) {
                term_ok = EvalColNullTestOnGpu(state, gcol, true);
            } else {
                if (gcol.dtype != TENZZA_DTYPE_BOOL) {
                    gcol = CastColumnOnGpu(state, gcol, LogicalType::BOOLEAN);
                }
                term_ok = expr_eval_detail::EvalUnaryVmOp(
                    state,
                    term.kind == CheckedTextGuardKind::IsTrue ? TENZZA_EOP_IS_TRUE
                                                              : TENZZA_EOP_IS_NOT_TRUE,
                    gcol, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            }
        }
        slot_guard = has_slot_guard
                         ? expr_eval_detail::EvalBinaryVmOp(state, TENZZA_EOP_AND, slot_guard,
                                                            term_ok, LogicalType::BOOLEAN,
                                                            TENZZA_DTYPE_BOOL)
                         : std::move(term_ok);
        has_slot_guard = true;
    }

    // 2. Evaluate the text source expression once (masked if fallible under guard/filter).
    DeviceColumn src_col;
    if (slot.source_needs_active_rows && (has_slot_guard || cur_table.has_filter_bitmask)) {
        DeviceColumn sel = has_slot_guard
                               ? ShareColumn(slot_guard)
                               : MakeConstantColumnOnGpu(Value::BOOLEAN(true),
                                                         LogicalType::BOOLEAN,
                                                         cur_table.row_count, state.device_id);
        src_col = expr_eval_detail::EvaluateSelectedBranch(
            state, cur_table, *slot.source_expr, sel, LogicalType::VARCHAR, site,
            slot.compiled_source.get());
    } else {
        src_col = EvaluateExprOnGpu(state, cur_table, *slot.source_expr, site,
                                    slot.compiled_source.get());
    }

    // 3. Parse via planner-stamped deterministic nullable GPU parser (zero probing).
    DeviceTable slot_mask_holder;
    const DeviceTable *parse_tbl = &cur_table;
    if (has_slot_guard) {
        slot_mask_holder =
            dyn_dispatch::MakeMaskedTableViewOnGpu(cur_table, slot_guard, state.device_id);
        parse_tbl = &slot_mask_holder;
    }

    DeviceColumn parsed_col;
    switch (slot.cast_kind) {
    case CheckedTextCastKind::StrictVarcharTryCast:
    case CheckedTextCastKind::TryVarcharTryCast:
        if (!dyn_dispatch::EvalCastOrTryCastVarcharOnGpu(state, *parse_tbl, src_col,
                                                         slot.target_type, true, parsed_col,
                                                         IntervalParseOp::None)) {
            throw NotImplementedException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY CheckedText native varchar parser unavailable");
        }
        break;
    case CheckedTextCastKind::StrictVarcharExtCast:
    case CheckedTextCastKind::TryVarcharExtCast:
        if (!dyn_dispatch::EvalExtendedCastOnGpu(state, *parse_tbl, src_col, slot.target_type,
                                                 true, parsed_col)) {
            throw NotImplementedException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY CheckedText extended varchar parser unavailable");
        }
        break;
    case CheckedTextCastKind::StrictIntervalText:
    case CheckedTextCastKind::TryIntervalText:
        if (!dyn_dispatch::EvalCastOrTryCastVarcharOnGpu(state, *parse_tbl, src_col,
                                                         slot.target_type, true, parsed_col,
                                                         IntervalParseOp::Value)) {
            throw NotImplementedException(
                "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY CheckedText native interval parser unavailable");
        }
        break;
    case CheckedTextCastKind::None:
    default:
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedText invalid CheckedTextCastKind");
    }

    const bool is_try_varchar = slot.cast_kind == CheckedTextCastKind::TryVarcharTryCast ||
                                slot.cast_kind == CheckedTextCastKind::TryVarcharExtCast;

    // 4. Separate genuine source NULL (or interval syntax NULL under TRY_CAST) from error rows.
    DeviceColumn parse_ok;
    if (!is_try_varchar) {
        if (slot.cast_kind == CheckedTextCastKind::TryIntervalText) {
            if (!parsed_col.has_nulls) {
                parse_ok = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN,
                                                   cur_table.row_count, state.device_id);
            } else {
                DeviceColumn is_null_or_err;
                if (!dyn_dispatch::EvalCastOrTryCastVarcharOnGpu(
                        state, *parse_tbl, src_col, LogicalType::BOOLEAN, true, is_null_or_err,
                        IntervalParseOp::IsNull)) {
                    throw NotImplementedException(
                        "[OWNER:EXECUTOR_EXEC] OPERATOR_TRY CheckedText interval error probe unavailable");
                }
                parse_ok = expr_eval_detail::EvalUnaryVmOp(
                    state, TENZZA_EOP_IS_NOT_NULL, is_null_or_err, LogicalType::BOOLEAN,
                    TENZZA_DTYPE_BOOL);
            }
        } else if (!parsed_col.has_nulls) {
            parse_ok = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN,
                                               cur_table.row_count, state.device_id);
        } else {
            DeviceColumn parsed_ok = EvalColNullTestOnGpu(state, parsed_col, false);
            if (!src_col.IsStoreRef() && !src_col.IsTransientDict() && !src_col.has_nulls &&
                src_col.ValidBitsPtr() == nullptr) {
                parse_ok = std::move(parsed_ok);
            } else {
                DeviceColumn src_null = EvalColNullTestOnGpu(state, src_col, true);
                parse_ok = expr_eval_detail::EvalBinaryVmOp(state, TENZZA_EOP_OR, src_null,
                                                            parsed_ok, LogicalType::BOOLEAN,
                                                            TENZZA_DTYPE_BOOL);
            }
        }
    }

    // 5. Append parsed column under its fresh synthetic binding and mask out error rows.
    idx_t existing_slot = 0;
    if (cur_table.FindColumnByBinding(slot.binding, existing_slot)) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedText synthetic column binding collision");
    }
    if (cur_table.bindings.size() > cur_table.columns.size()) {
        cur_table.bindings.resize(cur_table.columns.size());
    }
    const idx_t invalid_tbl = std::numeric_limits<idx_t>::max();
    while (cur_table.bindings.size() < cur_table.columns.size()) {
        cur_table.bindings.push_back(
            ColumnBinding(invalid_tbl, static_cast<idx_t>(cur_table.bindings.size())));
    }
    cur_table.columns.push_back(std::move(parsed_col));
    cur_table.bindings.push_back(slot.binding);

    if (is_try_varchar && !has_guards_ok) {
        return;
    }

    DeviceColumn slot_ok;
    if (is_try_varchar) {
        slot_ok = std::move(guards_ok);
    } else {
        slot_ok =
            has_slot_guard
                ? expr_eval_detail::EvalBinaryVmOp(
                      state, TENZZA_EOP_OR,
                      expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_NOT, slot_guard,
                                                      LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                      parse_ok, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
                : std::move(parse_ok);
        if (has_guards_ok) {
            slot_ok = expr_eval_detail::EvalBinaryVmOp(
                state, TENZZA_EOP_AND, slot_ok, guards_ok, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
    }

    DeviceBuffer slot_ok_bits = PackBoolColumnToBitmaskOnGpu(slot_ok, state.device_id);
    if (cur_table.has_filter_bitmask && !cur_table.filter_bitmask.Empty()) {
        slot_ok_bits = IntersectBitmasksOnGpu(cur_table.filter_bitmask, slot_ok_bits,
                                              cur_table.row_count, state.device_id);
    }
    cur_table.has_filter_bitmask = true;
    cur_table.filter_bitmask = std::move(slot_ok_bits);
    cur_table.has_filter_surviving_count = false;
    cur_table.filter_surviving_count = 0ULL;
    cur_table.filter_surviving_row_ids.Reset();

    all_ok = has_all_ok ? expr_eval_detail::EvalBinaryVmOp(state, TENZZA_EOP_AND, all_ok, slot_ok,
                                                           LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
                        : std::move(slot_ok);
    has_all_ok = true;
}

inline DeviceColumn EvalCompiledSqlTryPlanOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const CompiledSqlTryPlan &try_plan,
    const LogicalType &return_type, ExprLoweringSite site,
    const CompiledExprNode *compiled_child_opt) {
    if (try_plan.exec_mode == SqlTryExecMode::Unset) {
        throw InternalException("[OWNER:PLANNER_LOWER] OPERATOR_TRY has Unset SqlTryExecMode");
    }
    if (input.row_count == 0ULL) {
        return MakeAllNullColumnOnGpu(return_type, 0ULL, state.device_id);
    }
    ValidateActiveFilterMaskOrThrow(state, input);

    // CheckedText slots and guards are prebound strictly native GPU expressions;
    // only delegate masked-host scope when invoking body_try_plan.
    const bool open_masked_host =
        try_plan.allow_masked_host && try_plan.exec_mode != SqlTryExecMode::CheckedText;
    dyn_dispatch::ScopedAllowMaskedTryHostGuard scope(state, open_masked_host);

    switch (try_plan.exec_mode) {
    case SqlTryExecMode::IntervalParse: {
        if (try_plan.interval_parse == IntervalParseOp::None || !try_plan.bound_primary_expr ||
            !compiled_child_opt || compiled_child_opt->source_expr != try_plan.bound_primary_expr) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY IntervalParse missing compiled text source");
        }
        DeviceColumn source = EvaluateExprOnGpu(state, input, *try_plan.bound_primary_expr, site,
                                                compiled_child_opt);
        DeviceColumn parsed;
        if (!dyn_dispatch::EvalCastOrTryCastVarcharOnGpu(state, input, source, return_type,
                                                         true, parsed, try_plan.interval_parse)) {
            throw NotImplementedException(
                "[OWNER:EXECUTOR_EXEC] Native interval parser unavailable");
        }
        if (try_plan.interval_parse == IntervalParseOp::IsNotNull) {
            return expr_eval_detail::EvalUnaryVmOp(state, TENZZA_EOP_NOT, parsed,
                                                   LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        }
        return parsed;
    }

    case SqlTryExecMode::CheckedCast: {
        if (try_plan.checked_cast_spec == 0u || !try_plan.bound_primary_expr ||
            !compiled_child_opt || compiled_child_opt->source_expr != try_plan.bound_primary_expr) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedCast missing cast spec or compiled source");
        }
        DeviceColumn source = EvaluateExprOnGpu(state, input, *try_plan.bound_primary_expr, site,
                                                compiled_child_opt);
        const auto target = ResolveColumnType(return_type).dtype;
        fused_stage_op::ExprProgBuilder cast(1u, target,
                                             ::tenzza::try_evaluation::kExprNullOnError);
        cast.Col(0u, 0u, static_cast<uint8_t>(source.dtype));
        cast.Emit(TENZZA_EOP_CAST, 1u, 0u, 0u, 0u, static_cast<uint8_t>(target),
                  TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW | expr_cast::kLogicalCast,
                  0u, 0LL, try_plan.checked_cast_spec);
        return RunCompiledProgramOnGpu(state, cast.prog, {&source}, return_type);
    }

    case SqlTryExecMode::MaskedHostSlab: {
        if (!try_plan.allow_masked_host || !try_plan.host_op_expr) {
            throw InternalException(
                "[OWNER:PLAN_ADMIT] OPERATOR_TRY MaskedHostSlab lacks authorized host plan");
        }
        std::vector<size_t> input_slots;
        std::vector<uint8_t> col_needed;
        ResolveSqlTryInputSlots(try_plan, input, input_slots, col_needed);
        bool compacted_by_mask = false;
        bool empty_after_mask = false;
        DeviceTable active = CompactSqlTryActiveTable(state, input, col_needed, compacted_by_mask,
                                                      empty_after_mask);
        if (empty_after_mask) {
            return MakeAllNullColumnOnGpu(return_type, input.row_count, state.device_id);
        }
        DeviceColumn active_res = EvalSqlTrySlab(state, active, try_plan, input_slots);
        return compacted_by_mask
                   ? expr_eval_detail::ScatterCompactedColumnToMaskOnGpu(
                         state, active_res, input.filter_bitmask, input.row_count)
                   : std::move(active_res);
    }

    case SqlTryExecMode::VmNullOnError: {
        if (try_plan.allow_masked_host || !try_plan.vm_null_on_error_prog) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY VmNullOnError missing pre-lowered program");
        }
        DeviceColumn res;
        if (!expr_eval_detail::ExecuteLoweredProgramOnGpu(
                state, input, *try_plan.vm_null_on_error_prog, return_type, res)) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY VmNullOnError rejected by VM executor");
        }
        return res;
    }

    case SqlTryExecMode::TemporalNullOnError: {
        if (try_plan.allow_masked_host ||
            try_plan.temporal_handler == SqlTryTemporalHandler::None ||
            !try_plan.bound_primary_expr || !compiled_child_opt ||
            compiled_child_opt->source_expr != try_plan.bound_primary_expr ||
            try_plan.bound_primary_expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY TemporalNullOnError missing bound temporal plan");
        }
        const BoundFunctionExpression &fn =
            try_plan.bound_primary_expr->Cast<BoundFunctionExpression>();
        const CompiledExprNode &primary_node = *compiled_child_opt;
        auto eval_temporal_slice = [&](const DeviceTable &tbl) -> DeviceColumn {
            DeviceColumn res;
            if (!dyn_dispatch::EvalNullableTemporalOnGpu(
                    state, tbl, fn, try_plan.temporal_handler, primary_node, site, res)) {
                throw InternalException(
                    "[OWNER:PLANNER_LOWER] OPERATOR_TRY TemporalNullOnError rejected by temporal executor");
            }
            if (res.logical_type != return_type) {
                res = CastColumnOnGpu(state, res, return_type);
            }
            return res;
        };
        return RunSqlTrySamePlan(state, input, try_plan, return_type, eval_temporal_slice);
    }

    case SqlTryExecMode::Evaluate: {
        if (!try_plan.bound_primary_expr || !compiled_child_opt ||
            compiled_child_opt->source_expr != try_plan.bound_primary_expr) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY Evaluate missing compiled primary child");
        }
        if (try_plan.vm_null_on_error_prog) {
            if (try_plan.allow_masked_host || try_plan.checked_text_casts.empty()) {
                throw InternalException(
                    "[OWNER:PLANNER_LOWER] OPERATOR_TRY Evaluate VM plan missing text cast slots");
            }
            auto eval_vm_slots_slice = [&](const DeviceTable &tbl) -> DeviceColumn {
                DeviceTable cur_table =
                    ShareTableForCheckedSlots(tbl, try_plan.checked_text_casts.size());
                bool has_all_ok = false;
                DeviceColumn all_ok;
                for (size_t i = 0u; i < try_plan.checked_text_casts.size(); ++i) {
                    EvalCheckedTextSlotOnGpu(state, cur_table, try_plan.checked_text_casts[i], site,
                                             all_ok, has_all_ok);
                }
                DeviceColumn res;
                if (!expr_eval_detail::ExecuteLoweredProgramOnGpu(
                        state, cur_table, *try_plan.vm_null_on_error_prog, return_type, res)) {
                    throw InternalException(
                        "[OWNER:PLANNER_LOWER] OPERATOR_TRY Evaluate VM plan rejected by VM executor");
                }
                return res;
            };
            return RunSqlTrySamePlan(state, input, try_plan, return_type, eval_vm_slots_slice);
        }
        const Expression &primary_expr = *try_plan.bound_primary_expr;
        auto eval_expr_slice = [&](const DeviceTable &tbl) -> DeviceColumn {
            DeviceColumn res = EvaluateExprOnGpu(state, tbl, primary_expr, site, compiled_child_opt);
            if (res.logical_type != return_type) {
                res = CastColumnOnGpu(state, res, return_type);
            }
            return res;
        };
        return RunSqlTrySamePlan(state, input, try_plan, return_type, eval_expr_slice);
    }

    case SqlTryExecMode::CheckedText: {
        if (try_plan.checked_text_casts.empty() || !try_plan.body_try_plan ||
            try_plan.body_try_plan->exec_mode == SqlTryExecMode::CheckedText ||
            !compiled_child_opt) {
            throw InternalException(
                "[OWNER:PLANNER_LOWER] OPERATOR_TRY CheckedText missing slots or body plan");
        }
        const CompiledSqlTryPlan &body_plan = *try_plan.body_try_plan;
        auto eval_checked_slice = [&](const DeviceTable &tbl) -> DeviceColumn {
            DeviceTable cur_table =
                ShareTableForCheckedSlots(tbl, try_plan.checked_text_casts.size());

            bool has_all_ok = false;
            DeviceColumn all_ok;
            for (size_t i = 0u; i < try_plan.checked_text_casts.size(); ++i) {
                EvalCheckedTextSlotOnGpu(state, cur_table, try_plan.checked_text_casts[i], site,
                                         all_ok, has_all_ok);
            }

            DeviceColumn body_res = EvalCompiledSqlTryPlanOnGpu(
                state, cur_table, body_plan, return_type, site, compiled_child_opt);
            if (body_res.logical_type != return_type) {
                body_res = CastColumnOnGpu(state, body_res, return_type);
            }
            if (!has_all_ok || return_type.id() == LogicalTypeId::SQLNULL) {
                return body_res;
            }
            if (body_res.IsTransientDict()) {
                EnsureFlatOnGpu(body_res, state.device_id);
            }
            if (!body_res.IsNativeNested() && body_res.dtype == TENZZA_DTYPE_VARCHAR) {
                return expr_eval_detail::EvalCaseWhenVarcharLitVmOp(
                    state, all_ok, &body_res, false, true, std::string(), false, false,
                    std::string(), return_type);
            }
            return expr_eval_detail::EvalCaseWhenVmOp(
                state, all_ok, body_res,
                MakeAllNullColumnOnGpu(return_type, cur_table.row_count, state.device_id),
                return_type);
        };
        return RunSqlTrySamePlan(state, input, try_plan, return_type, eval_checked_slice);
    }

    case SqlTryExecMode::Unset:
    default:
        throw InternalException("[OWNER:PLANNER_LOWER] OPERATOR_TRY invalid SqlTryExecMode");
    }
}

} // namespace sql_try_op_detail

inline DeviceColumn EvalSqlTryOperatorOnGpu(
    ExecRuntimeState &state, const DeviceTable &input, const BoundOperatorExpression &op,
    ExprLoweringSite site = ExprLoweringSite::PROJECTION,
    const CompiledExprNode *compiled_opt = nullptr) {
    if (op.children.size() != 1u || !op.children[0]) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY requires exactly 1 child expression");
    }
    if (!compiled_opt || compiled_opt->kind != ExprOpDispatchKind::SqlTryOperator ||
        !compiled_opt->sql_try_plan) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY missing pre-compiled SqlTryPlan");
    }
    if (compiled_opt->source_expr != nullptr && compiled_opt->source_expr != &op) {
        throw InternalException(
            "[OWNER:PLANNER_LOWER] OPERATOR_TRY compiled plan expression mismatch");
    }
    const CompiledExprNode *child_node =
        compiled_opt->children.empty() ? nullptr : compiled_opt->children[0].get();
    return sql_try_op_detail::EvalCompiledSqlTryPlanOnGpu(
        state, input, *compiled_opt->sql_try_plan, op.return_type, site, child_node);
}

} // namespace tenzza
} // namespace duckdb
