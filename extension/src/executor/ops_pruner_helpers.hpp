// SPDX-License-Identifier: Apache-2.0
// Modular strict -std=c++11 helpers for ops_agg.cpp:
//   1. Direct multi-predicate masked string bitmask extraction & dispatch (F3).
//   2. Sibling cheap fixed predicate fusion & direct-to-bitmask E3 VM dispatch (F1).
//   3. Recursive span-native .tzdb RowGroup ZoneMap pruning (AND/OR/BETWEEN/IN) + span bitmask.
//   4. F9 RG ZoneMap Top-K pruning helpers & non-throwing payload expression guard.
#pragma once

#include "planner/expr_cast_policy.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/column_type.hpp"
#include "abi/string_expr_loader.hpp"
#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/row_group_pruner.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace ops_detail {
// Defined in ops_common.cpp.
bool TryCountBitmaskSetBitsOnGpu(ExecRuntimeState &state, const DeviceBuffer &bitmask,
                                 uint64_t row_count, uint64_t &count_out);
} // namespace ops_detail

namespace pruner_helpers {

inline uint64_t PackBindingKeyLocal(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}

inline ExpressionType FlipComparisonTypeLocal(ExpressionType et) {
    switch (et) {
    case ExpressionType::COMPARE_LESSTHAN: return ExpressionType::COMPARE_GREATERTHAN;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    case ExpressionType::COMPARE_GREATERTHAN: return ExpressionType::COMPARE_LESSTHAN;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ExpressionType::COMPARE_LESSTHANOREQUALTO;
    default: return et;
    }
}

inline bool InvertStringPredOpKind(LoweredStringOp &op) {
    switch (op.op_kind) {
    case TENZZA_STR_OP_EQ: op.op_kind = TENZZA_STR_OP_NEQ; op.like_desc.negated = 1u; return true;
    case TENZZA_STR_OP_NEQ: op.op_kind = TENZZA_STR_OP_EQ; op.like_desc.negated = 0u; return true;
    case TENZZA_STR_OP_LT: op.op_kind = TENZZA_STR_OP_GE; return true;
    case TENZZA_STR_OP_LE: op.op_kind = TENZZA_STR_OP_GT; return true;
    case TENZZA_STR_OP_GT: op.op_kind = TENZZA_STR_OP_LE; return true;
    case TENZZA_STR_OP_GE: op.op_kind = TENZZA_STR_OP_LT; return true;
    case TENZZA_STR_OP_CONTAINS:
    case TENZZA_STR_OP_PREFIX:
    case TENZZA_STR_OP_SUFFIX:
    case TENZZA_STR_OP_LIKE_MULTI_PERCENT:
        op.like_desc.negated = (op.like_desc.negated != 0u) ? 0u : 1u;
        return true;
    default: return false;
    }
}

// ============================================================================
// 1. Direct String Predicate Extraction & Fused Masked Bitmask Dispatch (F3)
// ============================================================================

inline bool TryExtractDirectStringPredOp(const Expression &expr, const DeviceTable &input,
                                         const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                         size_t &slot_out, LoweredStringOp &op_out) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    CheckNonBinaryCollationOrThrow(expr);

    ExprLoweringOptions opts;
    opts.site = ExprLoweringSite::WHERE_FILTER;
    opts.external_input_types.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);

    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered.ok) {
        if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) {
            throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        }
        return false;
    }
    if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL) return false;

    bool negated_wrap = false;
    const TenzzaExprInstr &i0 = lowered.program.instructions[0];
    if (lowered.program.num_instructions == 1u) {
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u ||
            i0.dst_reg != lowered.program.output_reg) return false;
    } else if (lowered.program.num_instructions == 2u) {
        const TenzzaExprInstr &i1 = lowered.program.instructions[1];
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u || i1.opcode != TENZZA_EOP_NOT ||
            i1.src0_reg != i0.dst_reg || i1.dst_reg != lowered.program.output_reg) return false;
        negated_wrap = true;
    } else return false;

    LoweredStringOp op = lowered.string_ops[0];
    if (!op.has_like_desc || op.op_kind < TENZZA_STR_OP_EQ || op.op_kind > TENZZA_STR_OP_LIKE_MULTI_PERCENT) return false;
    if (op.like_desc.case_insensitive != 0u && PatternHasNonAsciiBytes(op.pattern_storage)) return false;
    if (negated_wrap && !InvertStringPredOpKind(op)) return false;

    const ExprInputColumn &ic = lowered.inputs[0];
    size_t slot = input.columns.size();
    if (ic.is_bound_ref) {
        slot = static_cast<size_t>(ic.ref_index);
    } else {
        std::unordered_map<uint64_t, size_t>::const_iterator it = bind_to_slot.find(PackBindingKeyLocal(ic.binding));
        if (it != bind_to_slot.end()) slot = it->second;
    }
    if (slot >= input.columns.size() || input.columns[slot].dtype != TENZZA_DTYPE_VARCHAR ||
        input.columns[slot].host_source) return false;
    CheckNonBinaryCollationInTypeOrThrow(input.columns[slot].logical_type);

    op.like_desc.collation_is_non_binary = 0u;
    op.SyncPointers();
    slot_out = slot;
    op_out = std::move(op);
    return true;
}

inline bool TryEvalMaskedStringPredsOnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                          const std::vector<LoweredStringOp> &ops,
                                          const DeviceBuffer *in_mask_or_null,
                                          DeviceBuffer &out_mask_io, bool intersect) {
    if (ops.empty() || ops.size() > TENZZA_STRING_MASK_PRED_MAX_OPS ||
        str_col.dtype != TENZZA_DTYPE_VARCHAR || str_col.host_source) return false;
    for (size_t k = 0u; k < ops.size(); ++k) {
        if (ops[k].has_like_desc && ops[k].like_desc.case_insensitive != 0u &&
            PatternHasNonAsciiBytes(ops[k].pattern_storage)) {
            return false;
        }
    }
    TenzzaStringEvalPredBitmaskFn fn = GetStringEvalPredBitmaskFn();
    if (fn == nullptr) return false;
    if (state.disable_specializations && str_col.IsStoreRef()) return false;
    CheckNonBinaryCollationInTypeOrThrow(str_col.logical_type);
    const uint64_t n = str_col.row_count, words = BitmaskWordCount(n);
    if (n == 0ULL) { out_mask_io.Reset(); return true; }

    const uint64_t *in_ptr =
        (in_mask_or_null && !in_mask_or_null->Empty()) ? in_mask_or_null->As<uint64_t>() : nullptr;
    DeviceBuffer fresh_out;
    uint64_t *out_ptr = nullptr;
    bool wrote_fresh = false;
    if (intersect && !out_mask_io.Empty() && out_mask_io.IsUnique() &&
        out_mask_io.SizeBytes() >= words * sizeof(uint64_t)) {
        out_ptr = out_mask_io.As<uint64_t>();
    } else {
        fresh_out.Allocate(words * sizeof(uint64_t), state.device_id);
        out_ptr = fresh_out.As<uint64_t>();
        wrote_fresh = true;
        if (intersect && in_ptr == nullptr && !out_mask_io.Empty()) in_ptr = out_mask_io.As<uint64_t>();
    }

    TenzzaLikePatternDesc pats[TENZZA_STRING_MASK_PRED_MAX_OPS];
    TenzzaStringOpDesc op_descs[TENZZA_STRING_MASK_PRED_MAX_OPS];
    const uint32_t num_ops = static_cast<uint32_t>(ops.size());
    for (uint32_t k = 0u; k < num_ops; ++k) {
        pats[k] = ops[k].BuildLikeDesc();
        pats[k].collation_is_non_binary = 0u;
        op_descs[k].op_kind = static_cast<int32_t>(ops[k].op_kind);
        op_descs[k]._pad = 0u;
        op_descs[k].pattern = &pats[k];
    }
    const TenzzaColumnView str_view = str_col.MakeView();
    const uint8_t inter_flag = (!wrote_fresh && intersect) ? 1u : 0u;
    const int32_t rc = fn(&str_view, op_descs, num_ops, in_ptr, out_ptr, inter_flag, state.device_id);
    if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
        throw NotImplementedException("NON_BINARY_COLLATION: string_eval_pred_bitmask_v1");
    }
    if (rc != TENZZA_STRING_OK) return false;
    if (wrote_fresh) out_mask_io = std::move(fresh_out);
    state.RecordVariant(str_col.IsStoreRef() ? "str.s1_compressed" : "str.s2_flat",
                        str_col.IsStoreRef() ? "filtered_string_contains_count" : "streaming_text_min");
    state.RecordKernelLaunch(1ULL);
    return true;
}

// ============================================================================
// 2. Sibling Cheap Fixed Predicate Fusion & Direct-to-Bitmask E3 VM (F1)
// ============================================================================

inline bool IsSafeDirectBitmaskFixedType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    if (id == LogicalTypeId::SQLNULL || id == LogicalTypeId::VARCHAR ||
        id == LogicalTypeId::BLOB || id == LogicalTypeId::HUGEINT ||
        id == LogicalTypeId::UHUGEINT || id == LogicalTypeId::INTERVAL ||
        id == LogicalTypeId::UUID || id == LogicalTypeId::TIMESTAMP_TZ) return false;
    if (ResolveColumnType(t).UsesKeyEncoding()) return false;
    TenzzaDType dt = TENZZA_DTYPE_I64;
    uint8_t w = 0u, s = 0u;
    return ExprProgramLowerer::TryMapLogicalTypeToDType(t, dt, w, s) &&
           dt != TENZZA_DTYPE_VARCHAR && dt != TENZZA_DTYPE_I128;
}

inline bool SameFixedDTypeAndScale(const LogicalType &a, const LogicalType &b) {
    TenzzaDType adt = TENZZA_DTYPE_I64, bdt = TENZZA_DTYPE_I64;
    uint8_t aw = 0u, as = 0u, bw = 0u, bs = 0u;
    return ExprProgramLowerer::TryMapLogicalTypeToDType(a, adt, aw, as) &&
           ExprProgramLowerer::TryMapLogicalTypeToDType(b, bdt, bw, bs) && adt == bdt &&
           (a.id() != LogicalTypeId::DECIMAL || as == bs);
}

inline bool IsSafeDirectBitmaskFixedExpr(const Expression &expr) {
    if (!IsSafeDirectBitmaskFixedType(expr.return_type)) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) return true;
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        uint64_t meta = 0ULL;
        return ce.child && PlanGpuCast(ce.child->return_type, ce.return_type, meta) &&
               IsSafeDirectBitmaskFixedExpr(*ce.child);
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if (!cmp.left || !cmp.right) return false;
        if ((cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
             cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) &&
            !SameFixedDTypeAndScale(cmp.left->return_type, cmp.right->return_type)) return false;
    } else if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        if (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) {
            if (op.children.size() < 2u || op.children.size() > 9u || !op.children[0]) return false;
            for (size_t i = 1u; i < op.children.size(); ++i) {
                if (!op.children[i] ||
                    !SameFixedDTypeAndScale(op.children[0]->return_type,
                                               op.children[i]->return_type)) return false;
            }
        }
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        if (lname == "error" || lname == "strftime" ||
            (fn.return_type.id() == LogicalTypeId::DECIMAL && lname == "/")) return false;
    } else if (cls != ExpressionClass::BOUND_BETWEEN &&
               cls != ExpressionClass::BOUND_CONJUNCTION && cls != ExpressionClass::BOUND_CASE) {
        return false;
    }
    bool all_ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (all_ok && !IsSafeDirectBitmaskFixedExpr(child)) all_ok = false;
    });
    return all_ok;
}

inline bool IsCheapFusableFixedPred(const Expression &expr) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN || !IsSafeDirectBitmaskFixedExpr(expr)) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COMPARISON || cls == ExpressionClass::BOUND_BETWEEN ||
        cls == ExpressionClass::BOUND_CONJUNCTION || cls == ExpressionClass::BOUND_COLUMN_REF ||
        cls == ExpressionClass::BOUND_REF) return true;
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        return et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL ||
               et == ExpressionType::OPERATOR_NOT ||
               ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
                op.children.size() <= 9u);
    }
    return false;
}

inline bool TryEvalFixedPredsDirectToBitmaskOnGpu(ExecRuntimeState &state,
                                                  const DeviceTable &input,
                                                  const std::vector<const Expression *> &preds,
                                                  ExprLoweringSite site,
                                                  DeviceBuffer &bitmask_out,
                                                  const DeviceBuffer *in_bits_or_null = nullptr,
                                                  uint64_t *popcount_out_or_null = nullptr,
                                                  bool *has_popcount_out_or_null = nullptr) {
    if (has_popcount_out_or_null != nullptr) {
        *has_popcount_out_or_null = false;
    }
    if (preds.empty() || input.row_count == 0ULL) return false;
    if (state.disable_specializations && state.forced_variant == "expr.tiny_alu") {
        throw NotImplementedException(
            "INELIGIBLE_FORCED_VARIANT: expr.tiny_alu (disabled by TENZZA_DISABLE_SPECIALIZATIONS=1)");
    }
    if (state.forced_variant == "expr.e4_microtile" || state.forced_variant == "expr.e5_jit") {
        return false;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_vm == nullptr) return false;
    for (size_t i = 0u; i < preds.size(); ++i) {
        if (!preds[i] || !IsSafeDirectBitmaskFixedExpr(*preds[i])) return false;
    }

    unique_ptr<Expression> combined_holder;
    const Expression *root_expr = preds[0];
    if (preds.size() > 1u) {
        unique_ptr<BoundConjunctionExpression> conj =
            make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
        conj->children.reserve(preds.size());
        for (size_t i = 0u; i < preds.size(); ++i) conj->children.push_back(preds[i]->Copy());
        combined_holder = std::move(conj);
        root_expr = combined_holder.get();
    }

    ExprLoweringOptions opts;
    opts.site = site;
    opts.external_input_types.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);

    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*root_expr, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 ||
        lowered.produces_varchar || lowered.program.output_dtype != TENZZA_DTYPE_BOOL ||
        lowered.inputs.empty() || lowered.program.num_instructions == 0u ||
        lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) return false;

    std::vector<TenzzaColumnView> in_views;
    in_views.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i];
        idx_t col_idx = input.columns.size();
        if (ic.is_bound_ref) col_idx = ic.ref_index;
        else if (!input.FindColumnByBinding(ic.binding, col_idx)) return false;
        if (col_idx >= input.columns.size()) return false;
        const DeviceColumn &col = input.columns[col_idx];
        if (col.host_source || col.dtype == TENZZA_DTYPE_VARCHAR || col.dtype == TENZZA_DTYPE_I128) return false;
        in_views.push_back(col.MakeView());
    }

    TenzzaExprProgramDesc eff_prog = lowered.program;
    if (state.disable_specializations) {
        eff_prog.flags |= TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS;
    }

    const uint64_t n = input.row_count;
    const uint64_t *in_bits_ptr =
        (in_bits_or_null != nullptr && !in_bits_or_null->Empty()) ? in_bits_or_null->As<uint64_t>()
                                                                  : nullptr;
    // Always allocate a disjoint output bitmask (Mode F0 and TinyAlu declare __restrict__ ptrs).
    DeviceBuffer bits(BitmaskWordCount(n) * sizeof(uint64_t), state.device_id);

    const bool allow_e5_bitmask =
        !state.disable_specializations && state.forced_variant.empty() && HasExprEvalBitmaskSip();
    if (allow_e5_bitmask) {
        uint64_t sip_pop = 0ULL;
        uint64_t *sip_pop_ptr = (popcount_out_or_null != nullptr) ? &sip_pop : nullptr;
        const int32_t brc = DispatchExprEvalBitmaskSip(
            eff_prog, &in_views[0], static_cast<uint32_t>(in_views.size()), n, in_bits_ptr,
            nullptr, 0u, bits.As<uint64_t>(), sip_pop_ptr, state.device_id);
        if (brc == TENZZA_EXPR_OK) {
            state.RecordVariant("expr.e5_jit", "expression_get");
            state.RecordKernelLaunch(1ULL);
            bitmask_out = std::move(bits);
            if (popcount_out_or_null != nullptr) {
                *popcount_out_or_null = sip_pop;
                if (has_popcount_out_or_null != nullptr) {
                    *has_popcount_out_or_null = true;
                }
            }
            return true;
        }
        if (brc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
            throw OutOfRangeException("Overflow in GPU direct-bitmask predicate evaluation");
        }
    }

    TenzzaColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.d_data = nullptr;
    dst_v.d_valid_bits = bits.As<uint64_t>();
    dst_v.row_count = n;
    dst_v.dtype = TENZZA_DTYPE_BOOL;
    dst_v.storage_kind = TENZZA_STORAGE_FLAT;

    const TenzzaExprEvalTinyAluAccessorFn tiny_fn = GetExprEvalTinyAluFn();
    const bool allow_tiny_alu =
        !state.disable_specializations && (tiny_fn != nullptr) &&
        (state.forced_variant.empty() || state.forced_variant == "expr.tiny_alu");
    if (allow_tiny_alu) {
        const int32_t trc = tiny_fn(&eff_prog, &in_views[0],
                                    static_cast<uint32_t>(in_views.size()), in_bits_ptr, &dst_v,
                                    state.device_id);
        if (trc == TENZZA_EXPR_OK) {
            state.RecordVariant("expr.tiny_alu", "expression_get");
            state.RecordKernelLaunch(1ULL);
            bitmask_out = std::move(bits);
            if (popcount_out_or_null != nullptr) {
                const bool pc_ok =
                    ops_detail::TryCountBitmaskSetBitsOnGpu(state, bitmask_out, n, *popcount_out_or_null);
                if (has_popcount_out_or_null != nullptr) {
                    *has_popcount_out_or_null = pc_ok;
                }
            }
            return true;
        }
        if (trc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
            throw OutOfRangeException("Overflow in GPU direct-bitmask predicate evaluation");
        }
        if (state.forced_variant == "expr.tiny_alu") {
            return false;
        }
        std::memset(&dst_v, 0, sizeof(dst_v));
        dst_v.d_data = nullptr;
        dst_v.d_valid_bits = bits.As<uint64_t>();
        dst_v.row_count = n;
        dst_v.dtype = TENZZA_DTYPE_BOOL;
        dst_v.storage_kind = TENZZA_STORAGE_FLAT;
    }

    const int32_t rc = api.expr_eval_vm(&eff_prog, &in_views[0],
                                        static_cast<uint32_t>(in_views.size()), nullptr, 0u,
                                        &dst_v, state.device_id);
    if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
        throw OutOfRangeException("Overflow in GPU direct-bitmask predicate evaluation");
    }
    if (rc != TENZZA_EXPR_OK) return false;
    state.RecordVariant("expr.e3_bytecode_vm", "expression_get");
    state.RecordKernelLaunch(1ULL);
    if (in_bits_ptr != nullptr) {
        bits = IntersectBitmasksOnGpu(*in_bits_or_null, bits, n, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    bitmask_out = std::move(bits);
    if (popcount_out_or_null != nullptr) {
        const bool pc_ok =
            ops_detail::TryCountBitmaskSetBitsOnGpu(state, bitmask_out, n, *popcount_out_or_null);
        if (has_popcount_out_or_null != nullptr) {
            *has_popcount_out_or_null = pc_ok;
        }
    }
    return true;
}

// ============================================================================
// 3. Recursive .tzdb Row-Group ZoneMap Pruning (AND/OR/BETWEEN/IN) + Spans
// ============================================================================

struct TzdbZoneMapNode {
    enum Kind { AND_NODE = 0, OR_NODE = 1, CMP = 2, IS_NULL = 3, IS_NOT_NULL = 4, IN_LIST = 5 };
    Kind kind;
    uint32_t cidx;
    LogicalType col_type;
    ExpressionType cmp_type;
    Value cmp_val;
    std::vector<Value> in_vals;
    std::vector<TzdbZoneMapNode> children;
    TzdbZoneMapNode()
        : kind(CMP), cidx(0u), col_type(LogicalType::INVALID), cmp_type(ExpressionType::INVALID) {}
};

struct TzdbPruneColMeta {
    uint32_t cidx;
    LogicalType logical_type;
    bool is_row_id;
    TzdbPruneColMeta() : cidx(0u), logical_type(LogicalType::INVALID), is_row_id(false) {}
};

inline bool IsIntegralTypeIdLocal(LogicalTypeId id) {
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT ||
           id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

inline bool IsLosslessIntWideningLocal(const LogicalType &src_t, const LogicalType &dst_t) {
    const LogicalTypeId s = src_t.id(), d = dst_t.id();
    const bool sd = (d == LogicalTypeId::SMALLINT || d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT);
    const bool ud = (d == LogicalTypeId::USMALLINT || d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT);
    if (s == LogicalTypeId::TINYINT) return sd;
    if (s == LogicalTypeId::SMALLINT) return d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    if (s == LogicalTypeId::INTEGER) return d == LogicalTypeId::BIGINT;
    if (s == LogicalTypeId::UTINYINT) return sd || ud;
    if (s == LogicalTypeId::USMALLINT) {
        return d == LogicalTypeId::UINTEGER || d == LogicalTypeId::UBIGINT ||
               d == LogicalTypeId::INTEGER || d == LogicalTypeId::BIGINT;
    }
    return s == LogicalTypeId::UINTEGER && (d == LogicalTypeId::UBIGINT || d == LogicalTypeId::BIGINT);
}

inline bool TryNarrowConstValueLocal(const Value &in_val, const LogicalType &dst_type, Value &out_val) {
    if (in_val.IsNull()) return false;
    if (in_val.type() == dst_type) { out_val = in_val; return true; }
    try {
        Value narrowed = in_val.DefaultCastAs(dst_type);
        Value rt = narrowed.DefaultCastAs(in_val.type());
        if (!narrowed.IsNull() && !rt.IsNull() && rt == in_val) { out_val = std::move(narrowed); return true; }
    } catch (...) { return false; }
    return false;
}

inline TzdbZoneMapNode MakeCmpZoneMapNode(uint32_t cidx, const LogicalType &col_type,
                                          ExpressionType op, const Value &val) {
    TzdbZoneMapNode n;
    n.kind = TzdbZoneMapNode::CMP; n.cidx = cidx; n.col_type = col_type; n.cmp_type = op; n.cmp_val = val;
    return n;
}

inline bool ResolveDirectPruneCol(const Expression &e, const TzdbTableHandle &tz,
                                  const std::vector<TzdbPruneColMeta> &cols,
                                  const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                  size_t &slot_out, bool &was_widened_out) {
    was_widened_out = false;
    const Expression *cur = &e;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = cur->Cast<BoundCastExpression>();
        if (!ce.try_cast && ce.child && IsLosslessIntWideningLocal(ce.child->return_type, ce.return_type)) {
            cur = ce.child.get();
            was_widened_out = true;
        }
    }
    const ExpressionClass cls = cur->GetExpressionClass();
    size_t idx = cols.size();
    if (cls == ExpressionClass::BOUND_REF) {
        idx = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
    } else if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        std::unordered_map<uint64_t, size_t>::const_iterator it = bind_to_slot.find(PackBindingKeyLocal(cr.binding));
        if (it != bind_to_slot.end()) idx = it->second;
    }
    if (idx < cols.size() && !cols[idx].is_row_id && cols[idx].cidx < tz.num_cols()) {
        slot_out = idx;
        return true;
    }
    return false;
}

inline bool TryBuildTzdbZoneMapNode(const Expression &e, const TzdbTableHandle &tz,
                                    const std::vector<TzdbPruneColMeta> &cols,
                                    const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                    int depth, bool &abort_all_out, TzdbZoneMapNode &out_node) {
    if (e.IsVolatile() || e.HasSubquery() || ExprContainsErrorFunction(e)) { abort_all_out = true; return false; }
    if (depth > 32) return false;
    const ExpressionClass cls = e.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONJUNCTION) {
        const BoundConjunctionExpression &cj = e.Cast<BoundConjunctionExpression>();
        const ExpressionType et = cj.GetExpressionType();
        if ((et != ExpressionType::CONJUNCTION_AND && et != ExpressionType::CONJUNCTION_OR) || cj.children.empty()) {
            return false;
        }
        TzdbZoneMapNode node;
        node.kind = (et == ExpressionType::CONJUNCTION_AND) ? TzdbZoneMapNode::AND_NODE : TzdbZoneMapNode::OR_NODE;
        node.children.reserve(cj.children.size());
        for (size_t i = 0u; i < cj.children.size(); ++i) {
            if (!cj.children[i]) { abort_all_out = true; return false; }
            TzdbZoneMapNode ch;
            const bool ok = TryBuildTzdbZoneMapNode(*cj.children[i], tz, cols, bind_to_slot, depth + 1, abort_all_out, ch);
            if (abort_all_out) return false;
            if (ok) node.children.push_back(std::move(ch));
            else if (et == ExpressionType::CONJUNCTION_OR) return false;
        }
        if (node.children.empty()) return false;
        out_node = (node.children.size() == 1u) ? std::move(node.children[0]) : std::move(node);
        return true;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const BoundComparisonExpression &cmp = e.Cast<BoundComparisonExpression>();
        const ExpressionType et = cmp.GetExpressionType();
        if ((et != ExpressionType::COMPARE_EQUAL && et != ExpressionType::COMPARE_NOTEQUAL &&
             et != ExpressionType::COMPARE_LESSTHAN && et != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
             et != ExpressionType::COMPARE_GREATERTHAN && et != ExpressionType::COMPARE_GREATERTHANOREQUALTO) ||
            !cmp.left || !cmp.right) return false;
        size_t fslot = 0u;
        bool was_widened = false;
        ExpressionType eff_op = et;
        const Value *cval = nullptr;
        if (ResolveDirectPruneCol(*cmp.left, tz, cols, bind_to_slot, fslot, was_widened) &&
            cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            cval = &cmp.right->Cast<BoundConstantExpression>().value;
        } else if (ResolveDirectPruneCol(*cmp.right, tz, cols, bind_to_slot, fslot, was_widened) &&
                   cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            eff_op = FlipComparisonTypeLocal(et);
            cval = &cmp.left->Cast<BoundConstantExpression>().value;
        }
        Value eff_val;
        if (cval == nullptr || cval->IsNull()) return false;
        if (was_widened) {
            if (!TryNarrowConstValueLocal(*cval, cols[fslot].logical_type, eff_val)) return false;
        } else eff_val = *cval;
        out_node = MakeCmpZoneMapNode(cols[fslot].cidx, cols[fslot].logical_type, eff_op, eff_val);
        return true;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const BoundBetweenExpression &bt = e.Cast<BoundBetweenExpression>();
        size_t fslot = 0u;
        bool was_widened = false;
        if (!bt.input || !bt.lower || !bt.upper ||
            !ResolveDirectPruneCol(*bt.input, tz, cols, bind_to_slot, fslot, was_widened) ||
            bt.lower->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
            bt.upper->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &lv = bt.lower->Cast<BoundConstantExpression>().value;
        const Value &uv = bt.upper->Cast<BoundConstantExpression>().value;
        TzdbZoneMapNode and_n;
        and_n.kind = TzdbZoneMapNode::AND_NODE;
        Value eff_v;
        if (!lv.IsNull() && (!was_widened || TryNarrowConstValueLocal(lv, cols[fslot].logical_type, eff_v))) {
            and_n.children.push_back(MakeCmpZoneMapNode(
                cols[fslot].cidx, cols[fslot].logical_type,
                bt.lower_inclusive ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_GREATERTHAN,
                was_widened ? eff_v : lv));
        }
        if (!uv.IsNull() && (!was_widened || TryNarrowConstValueLocal(uv, cols[fslot].logical_type, eff_v))) {
            and_n.children.push_back(MakeCmpZoneMapNode(
                cols[fslot].cidx, cols[fslot].logical_type,
                bt.upper_inclusive ? ExpressionType::COMPARE_LESSTHANOREQUALTO : ExpressionType::COMPARE_LESSTHAN,
                was_widened ? eff_v : uv));
        }
        if (and_n.children.empty()) return false;
        out_node = (and_n.children.size() == 1u) ? std::move(and_n.children[0]) : std::move(and_n);
        return true;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = e.Cast<BoundOperatorExpression>();
        const ExpressionType et = op.GetExpressionType();
        size_t fslot = 0u;
        bool was_widened = false;
        if ((et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            op.children.size() == 1u && op.children[0] &&
            ResolveDirectPruneCol(*op.children[0], tz, cols, bind_to_slot, fslot, was_widened)) {
            out_node = TzdbZoneMapNode();
            out_node.kind = (et == ExpressionType::OPERATOR_IS_NULL) ? TzdbZoneMapNode::IS_NULL
                                                                     : TzdbZoneMapNode::IS_NOT_NULL;
            out_node.cidx = cols[fslot].cidx;
            out_node.col_type = cols[fslot].logical_type;
            return true;
        }
        if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u && op.children[0] &&
            ResolveDirectPruneCol(*op.children[0], tz, cols, bind_to_slot, fslot, was_widened)) {
            std::vector<Value> vals;
            vals.reserve(op.children.size() - 1u);
            for (size_t c = 1u; c < op.children.size(); ++c) {
                if (!op.children[c] || op.children[c]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
                    return false;
                }
                const Value &cv = op.children[c]->Cast<BoundConstantExpression>().value;
                if (cv.IsNull()) continue;
                Value eff_cv = cv;
                if (was_widened && !TryNarrowConstValueLocal(cv, cols[fslot].logical_type, eff_cv)) return false;
                vals.push_back(std::move(eff_cv));
            }
            if (vals.empty()) return false;
            out_node = TzdbZoneMapNode();
            out_node.kind = TzdbZoneMapNode::IN_LIST;
            out_node.cidx = cols[fslot].cidx;
            out_node.col_type = cols[fslot].logical_type;
            out_node.in_vals = std::move(vals);
            return true;
        }
    }
    return false;
}

inline bool EvalTzdbZoneMapNodeForRg(const TzdbTableHandle &tz, const TzdbZoneMapNode &node,
                                     uint32_t rg) {
    switch (node.kind) {
    case TzdbZoneMapNode::AND_NODE:
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (!EvalTzdbZoneMapNodeForRg(tz, node.children[i], rg)) return false;
        }
        return true;
    case TzdbZoneMapNode::OR_NODE:
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (EvalTzdbZoneMapNodeForRg(tz, node.children[i], rg)) return true;
        }
        return false;
    case TzdbZoneMapNode::CMP:
        return RowGroupPruner::EvalTzdbComparisonValue(
            tz.col_schema(node.cidx), tz.chunk(node.cidx, rg), node.cmp_type, node.cmp_val,
            node.col_type);
    case TzdbZoneMapNode::IS_NULL:
        return tz.chunk(node.cidx, rg).zone_map.null_count > 0ULL;
    case TzdbZoneMapNode::IS_NOT_NULL: {
        const TzdbChunkDesc &cd = tz.chunk(node.cidx, rg);
        return cd.row_count > 0u && cd.validity_mode != TZDB_VAL_ALL_NULL &&
               cd.zone_map.null_count < cd.row_count;
    }
    case TzdbZoneMapNode::IN_LIST: {
        const TzdbChunkDesc &cd = tz.chunk(node.cidx, rg);
        const TzdbColSchema &sc = tz.col_schema(node.cidx);
        for (size_t j = 0u; j < node.in_vals.size(); ++j) {
            if (RowGroupPruner::EvalTzdbComparisonValue(sc, cd, ExpressionType::COMPARE_EQUAL,
                                                        node.in_vals[j], node.col_type)) return true;
        }
        return false;
    }
    default: return true;
    }
}

inline bool TryPruneTzdbRowGroupsRecursive(const TzdbTableHandle &tz,
                                           const std::vector<TzdbPruneColMeta> &cols,
                                           const vector<ColumnBinding> &filter_bindings,
                                           const vector<unique_ptr<Expression>> &all_preds,
                                           RowGroupPruneResult &pr_out) {
    pr_out.Clear();
    if (tz.rg_count() == 0u || all_preds.empty()) return false;
    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(filter_bindings.size());
    for (size_t i = 0u; i < filter_bindings.size() && i < cols.size(); ++i) {
        bind_to_slot[PackBindingKeyLocal(filter_bindings[i])] = i;
    }
    TzdbZoneMapNode root;
    root.kind = TzdbZoneMapNode::AND_NODE;
    bool abort_all = false;
    for (size_t i = 0u; i < all_preds.size(); ++i) {
        if (!all_preds[i]) return false;
        TzdbZoneMapNode ch;
        if (TryBuildTzdbZoneMapNode(*all_preds[i], tz, cols, bind_to_slot, 0, abort_all, ch)) {
            root.children.push_back(std::move(ch));
        }
        if (abort_all) return false;
    }
    if (root.children.empty()) return false;
    const uint32_t num_rgs = tz.rg_count();
    pr_out.total_rgs = num_rgs;
    pr_out.total_rows = tz.total_rows();
    pr_out.surviving.reserve(num_rgs);
    for (uint32_t rg = 0u; rg < num_rgs; ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc == 0u) { pr_out.pruned_rgs += 1u; continue; }
        if (EvalTzdbZoneMapNodeForRg(tz, root, rg)) {
            RowGroupInfo info;
            info.rg_idx = rg; info.row_start = tz.row_start(rg); info.row_count = rc;
            pr_out.surviving.push_back(info);
            pr_out.surviving_rows += static_cast<uint64_t>(rc);
        } else pr_out.pruned_rgs += 1u;
    }
    return true;
}

inline DeviceBuffer BuildCompactSpanBitmaskOnGpu(
    const std::vector<std::pair<uint64_t, uint64_t>> &spans, uint64_t total_rows, int32_t device_id) {
    const uint64_t words = BitmaskWordCount(total_rows);
    DeviceBuffer bits(words * sizeof(uint64_t), device_id);
    if (total_rows == 0ULL || words == 0ULL) return bits;
    bits.Memset(0, words * sizeof(uint64_t));
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasDeviceMemoryApi()) return bits;
    uint64_t *d_words = bits.As<uint64_t>();
    std::unordered_map<uint64_t, uint64_t> bwords;
    for (size_t s = 0u; s < spans.size(); ++s) {
        const uint64_t lo = spans[s].first, len = spans[s].second;
        if (len == 0ULL || lo >= total_rows) continue;
        const uint64_t hi = std::min<uint64_t>(total_rows, lo + len);
        const uint64_t w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
        const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL), b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
        if (w_lo == w_hi) {
            const uint32_t w = b_hi - b_lo + 1u;
            bwords[w_lo] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo);
        } else {
            bwords[w_lo] |= (~0ULL) << b_lo;
            bwords[w_hi] |= (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
            if (w_hi > w_lo + 1ULL) {
                CheckPrimStatus(papi.device_memset(d_words + (w_lo + 1ULL), 0xFF,
                                                  (w_hi - w_lo - 1ULL) * sizeof(uint64_t), device_id),
                               "BuildCompactSpanBitmaskOnGpu:memset");
            }
        }
    }
    for (std::unordered_map<uint64_t, uint64_t>::const_iterator it = bwords.begin(); it != bwords.end(); ++it) {
        const uint64_t wv = it->second;
        CheckPrimStatus(papi.memcpy_h2d(d_words + it->first, &wv, sizeof(uint64_t), device_id),
                       "BuildCompactSpanBitmaskOnGpu:h2d");
    }
    return bits;
}

// ============================================================================
// 4. F9 RG Zone-Map Top-K Pruning & Non-Throwing Payload Expression Guards
// ============================================================================

inline bool IsSafeNonThrowingCastLocal(const LogicalType &src_t, const LogicalType &dst_t) {
    if (src_t == dst_t || IsLosslessIntWideningLocal(src_t, dst_t)) return true;
    const LogicalTypeId sid = src_t.id(), did = dst_t.id();
    if (did == LogicalTypeId::VARCHAR) return true;
    if ((did == LogicalTypeId::DOUBLE || did == LogicalTypeId::FLOAT) &&
        (IsIntegralTypeIdLocal(sid) || sid == LogicalTypeId::BOOLEAN ||
         sid == LogicalTypeId::FLOAT || sid == LogicalTypeId::DECIMAL)) return true;
    if (did == LogicalTypeId::BOOLEAN && IsIntegralTypeIdLocal(sid)) return true;
    return (sid == LogicalTypeId::DATE && did == LogicalTypeId::TIMESTAMP) ||
           (sid == LogicalTypeId::TIMESTAMP && did == LogicalTypeId::DATE);
}

inline bool IsNonThrowingPayloadExpr(const Expression &expr) {
    if (expr.IsVolatile() || expr.HasSubquery() || ExprContainsErrorFunction(expr)) return false;
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF ||
        cls == ExpressionClass::BOUND_CONSTANT) return true;
    if (cls == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child ||
            (!ce.try_cast && !IsSafeNonThrowingCastLocal(ce.child->return_type, ce.return_type))) {
            return false;
        }
    } else if (cls == ExpressionClass::BOUND_OPERATOR) {
        const ExpressionType et = expr.Cast<BoundOperatorExpression>().GetExpressionType();
        if (et != ExpressionType::OPERATOR_IS_NULL && et != ExpressionType::OPERATOR_IS_NOT_NULL &&
            et != ExpressionType::OPERATOR_NOT && et != ExpressionType::OPERATOR_COALESCE &&
            et != ExpressionType::COMPARE_IN && et != ExpressionType::COMPARE_NOT_IN) return false;
    } else if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = StringUtil::Lower(fn.function.name);
        static const char *const kAlwaysSafeFns[] = {
            "lower", "lcase", "upper", "ucase", "trim", "btrim", "ltrim", "rtrim", "substring",
            "substr", "left", "right", "length", "strlen", "octet_length", "char_length",
            "character_length", "strpos", "instr", "position", "concat", "||", "concat_ws",
            "replace", "prefix", "suffix", "contains", "~~", "!~~", "~~*", "!~~*", "date_trunc",
            "date_part", "extract", "year", "month", "day", "hour", "minute", "second",
            "dayofweek", "dayofyear", "week", "quarter", "epoch", "nullif", "greatest", "least",
            "sign", "&", "|", "xor", "~"};
        static const char *const kFloatSafeFns[] = {
            "+", "-", "*", "/", "abs", "exp", "floor", "ceil", "ceiling", "trunc", "round"};
        bool fn_safe = StringUtil::StartsWith(lname, "__internal_decompress_");
        for (size_t i = 0u; !fn_safe && i < sizeof(kAlwaysSafeFns) / sizeof(kAlwaysSafeFns[0]); ++i) {
            if (lname == kAlwaysSafeFns[i]) fn_safe = true;
        }
        const bool is_float_out = (fn.return_type.id() == LogicalTypeId::FLOAT ||
                                   fn.return_type.id() == LogicalTypeId::DOUBLE);
        for (size_t i = 0u;
             !fn_safe && is_float_out && i < sizeof(kFloatSafeFns) / sizeof(kFloatSafeFns[0]); ++i) {
            if (lname == kFloatSafeFns[i]) fn_safe = true;
        }
        if (!fn_safe &&
            (lname == "regexp_replace" || lname == "regexp_matches" ||
             lname == "regexp_full_match" || (lname == "regexp_extract" && fn.children.size() == 2u)) &&
            fn.children.size() >= 2u && fn.children[1] &&
            fn.children[1]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) fn_safe = true;
        if (!fn_safe) return false;
    } else if (cls != ExpressionClass::BOUND_COMPARISON && cls != ExpressionClass::BOUND_BETWEEN &&
               cls != ExpressionClass::BOUND_CONJUNCTION && cls != ExpressionClass::BOUND_CASE) {
        return false;
    }
    bool all_ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (all_ok && !IsNonThrowingPayloadExpr(child)) all_ok = false;
    });
    return all_ok;
}

inline size_t PruneUnfilteredTopKRowGroupsByZoneMap(const TzdbTableHandle *tz_or_null,
                                                    uint32_t ord0_cidx, uint64_t target_window,
                                                    bool descending, bool nulls_first,
                                                    std::vector<RowGroupInfo> &rgs_inout) {
    if (target_window == 0ULL || rgs_inout.size() < 2u) return 0u;
    struct RgGuarantee { int64_t bound; uint64_t rows; };
    std::vector<RgGuarantee> gs;
    gs.reserve(rgs_inout.size());
    uint64_t guaranteed_nulls = 0ULL;
    for (size_t i = 0u; i < rgs_inout.size(); ++i) {
        const RowGroupInfo &rg = rgs_inout[i];
        uint64_t gn = 0ULL, gnn = 0ULL;
        if (tz_or_null && ord0_cidx < tz_or_null->num_cols() && rg.rg_idx < tz_or_null->rg_count()) {
            const TzdbChunkDesc &cd = tz_or_null->chunk(ord0_cidx, rg.rg_idx);
            gn = std::min<uint64_t>(static_cast<uint64_t>(cd.row_count), cd.zone_map.null_count);
            if (rg.has_order_minmax && cd.row_count > gn) gnn = static_cast<uint64_t>(cd.row_count) - gn;
        } else if (rg.has_order_minmax && !rg.order_can_have_null) {
            gnn = static_cast<uint64_t>(rg.row_count);
        }
        guaranteed_nulls += gn;
        if (gnn > 0ULL) gs.push_back(RgGuarantee{descending ? rg.order_min : rg.order_max, gnn});
    }
    if (nulls_first && guaranteed_nulls >= target_window) {
        std::vector<RowGroupInfo> kept;
        for (size_t i = 0u; i < rgs_inout.size(); ++i) {
            if (rgs_inout[i].order_can_have_null) kept.push_back(rgs_inout[i]);
        }
        const size_t pr = rgs_inout.size() - kept.size();
        if (pr > 0u && !kept.empty()) { rgs_inout = std::move(kept); return pr; }
        return 0u;
    }
    if (gs.empty()) return 0u;
    std::sort(gs.begin(), gs.end(), [descending](const RgGuarantee &a, const RgGuarantee &b) {
        return descending ? (a.bound > b.bound) : (a.bound < b.bound);
    });
    uint64_t acc = nulls_first ? guaranteed_nulls : 0ULL;
    bool have_cut = false;
    int64_t cut = 0LL;
    for (size_t i = 0u; i < gs.size(); ++i) {
        acc += gs[i].rows;
        if (acc >= target_window) { cut = gs[i].bound; have_cut = true; break; }
    }
    if (!have_cut) return 0u;
    std::vector<RowGroupInfo> kept;
    kept.reserve(rgs_inout.size());
    for (size_t i = 0u; i < rgs_inout.size(); ++i) {
        const RowGroupInfo &rg = rgs_inout[i];
        bool drop = false;
        if (rg.has_order_minmax) {
            if (!nulls_first || !rg.order_can_have_null) {
                drop = descending ? (rg.order_max < cut) : (rg.order_min > cut);
            }
        } else if (!nulls_first && tz_or_null && ord0_cidx < tz_or_null->num_cols() &&
                   rg.rg_idx < tz_or_null->rg_count()) {
            const TzdbChunkDesc &cd = tz_or_null->chunk(ord0_cidx, rg.rg_idx);
            drop = (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL || cd.zone_map.null_count >= cd.row_count);
        }
        if (!drop) kept.push_back(rg);
    }
    const size_t pr = rgs_inout.size() - kept.size();
    if (pr > 0u && !kept.empty()) { rgs_inout = std::move(kept); return pr; }
    return 0u;
}

inline bool ExtractTopKKeyInt64(const Value &val, const LogicalType &col_type, bool &is_null_out, int64_t &val_out) {
    if (val.IsNull()) { is_null_out = true; val_out = 0LL; return true; }
    is_null_out = false;
    if (col_type.InternalType() == PhysicalType::BOOL) { val_out = BooleanValue::Get(val) ? 1LL : 0LL; return true; }
    return RowGroupPruner::ExtractFixedInt64Value(val, col_type, val_out);
}

inline bool BuildRowIdsFromRowGroupsOnGpu(ExecRuntimeState &state,
                                          const std::vector<RowGroupInfo> &rgs,
                                          DeviceBuffer &d_ids_out, uint64_t &total_rows_out) {
    d_ids_out.Reset(); total_rows_out = 0ULL;
    std::vector<std::pair<uint64_t, uint64_t>> spans, merged;
    spans.reserve(rgs.size());
    for (size_t i = 0u; i < rgs.size(); ++i) {
        if (rgs[i].row_count > 0u) spans.push_back(std::make_pair(rgs[i].row_start, static_cast<uint64_t>(rgs[i].row_count)));
    }
    if (spans.empty()) return true;
    std::sort(spans.begin(), spans.end(),
              [](const std::pair<uint64_t, uint64_t> &a, const std::pair<uint64_t, uint64_t> &b) { return a.first < b.first; });
    uint64_t total = 0ULL;
    for (size_t i = 0u; i < spans.size(); ++i) {
        if (!merged.empty() && merged.back().first + merged.back().second == spans[i].first) {
            merged.back().second += spans[i].second;
        } else merged.push_back(spans[i]);
        total += spans[i].second;
    }
    if (total == 0ULL || total > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (merged.size() == 1u) {
        d_ids_out = MakeArangeI32OnGpu(static_cast<int64_t>(merged[0].first), merged[0].second, state.device_id);
        state.RecordKernelLaunch(1ULL);
        total_rows_out = merged[0].second;
        return true;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.fill_spans_u32 != nullptr && merged.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        std::vector<uint32_t> h_st(merged.size()), h_off(merged.size()), h_ln(merged.size());
        uint64_t run = 0ULL;
        for (size_t s = 0u; s < merged.size(); ++s) {
            h_st[s] = static_cast<uint32_t>(merged[s].first);
            h_off[s] = static_cast<uint32_t>(run);
            h_ln[s] = static_cast<uint32_t>(merged[s].second);
            run += merged[s].second;
        }
        d_ids_out.Allocate(run * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.fill_spans_u32(&h_st[0], &h_off[0], &h_ln[0], static_cast<uint32_t>(merged.size()),
                                           run, d_ids_out.As<uint32_t>(), state.device_id),
                       "BuildRowIdsFromRowGroupsOnGpu:fill_spans_u32");
        state.RecordKernelLaunch(1ULL);
        total_rows_out = run;
        return true;
    }
    std::vector<uint32_t> h_ids;
    h_ids.reserve(static_cast<size_t>(total));
    for (size_t s = 0u; s < merged.size(); ++s) {
        for (uint32_t k = 0u; k < static_cast<uint32_t>(merged[s].second); ++k) {
            h_ids.push_back(static_cast<uint32_t>(merged[s].first) + k);
        }
    }
    d_ids_out.Allocate(static_cast<uint64_t>(h_ids.size()) * sizeof(uint32_t), state.device_id);
    d_ids_out.CopyFromHost(&h_ids[0], static_cast<uint64_t>(h_ids.size()) * sizeof(uint32_t));
    total_rows_out = static_cast<uint64_t>(h_ids.size());
    return true;
}

} // namespace pruner_helpers
} // namespace tenzza
} // namespace duckdb
