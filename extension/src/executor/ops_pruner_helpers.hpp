// SPDX-License-Identifier: Apache-2.0
// Modular strict -std=c++11 helpers for predicate bitmask dispatch and .tzdb ZoneMap pruning:
//   1. Direct multi-predicate masked string bitmask extraction & dispatch (F3).
//   2. Sibling cheap fixed predicate fusion & direct-to-bitmask E3/TinyAlu/E5 dispatch (F1).
//   3. Recursive span-native .tzdb RowGroup ZoneMap pruning (AND/OR/BETWEEN/IN) + span bitmask.
//   4. F9 RG ZoneMap Top-K pruning helpers & non-throwing payload expression guard.
// ZERO optimizer/ includes; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations;
// ZERO static estimates (SC-19b); ZERO Try* defs/decls (SC-19a).
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval.hpp"
#include "executor/ops_internal.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"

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
namespace pruner_helpers {

inline uint64_t PackBindingKeyLocal(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32) ^ static_cast<uint64_t>(b.column_index);
}
inline ExpressionType FlipComparisonTypeLocal(ExpressionType et) { return ast_analysis::FlipComparisonType(et); }
inline bool IsPrunerTier1Base(const ExecRuntimeState &state) {
    return (state.active_node_plan != nullptr && state.active_node_plan->execution_tier == ExecutionTier::Tier1Base) ||
           (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base);
}
inline bool InvertStringPredOpKind(LoweredStringOp &op) {
    switch (op.op_kind) {
    case TENZZA_STR_OP_EQ: op.op_kind = TENZZA_STR_OP_NEQ; op.like_desc.negated = 1u; return true;
    case TENZZA_STR_OP_NEQ: op.op_kind = TENZZA_STR_OP_EQ; op.like_desc.negated = 0u; return true;
    case TENZZA_STR_OP_LT: op.op_kind = TENZZA_STR_OP_GE; return true;
    case TENZZA_STR_OP_LE: op.op_kind = TENZZA_STR_OP_GT; return true;
    case TENZZA_STR_OP_GT: op.op_kind = TENZZA_STR_OP_LE; return true;
    case TENZZA_STR_OP_GE: op.op_kind = TENZZA_STR_OP_LT; return true;
    case TENZZA_STR_OP_CONTAINS: case TENZZA_STR_OP_PREFIX: case TENZZA_STR_OP_SUFFIX: case TENZZA_STR_OP_LIKE_MULTI_PERCENT:
        op.like_desc.negated = (op.like_desc.negated != 0u) ? 0u : 1u; return true;
    default: return false;
    }
}

// 1. Direct String Predicate Extraction & Fused Masked Bitmask Dispatch (F3)
inline bool ExtractDirectStringPredOp(const Expression &expr, const DeviceTable &input,
                                      const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                      size_t &slot_out, LoweredStringOp &op_out) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    CheckNonBinaryCollationOrThrow(expr);
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::WHERE_FILTER;
    opts.external_input_types.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered.ok) {
        if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        return false;
    }
    if (lowered.inputs.size() != 1u || lowered.string_ops.size() != 1u || lowered.program.output_dtype != TENZZA_DTYPE_BOOL) return false;
    bool negated_wrap = false;
    const TenzzaExprInstr &i0 = lowered.program.instructions[0];
    if (lowered.program.num_instructions == 1u) {
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u || i0.dst_reg != lowered.program.output_reg) return false;
    } else if (lowered.program.num_instructions == 2u) {
        const TenzzaExprInstr &i1 = lowered.program.instructions[1];
        if (i0.opcode != TENZZA_EOP_STRING_PRED_REF || i0.src0_reg != 0u || i1.opcode != TENZZA_EOP_NOT ||
            i1.src0_reg != i0.dst_reg || i1.dst_reg != lowered.program.output_reg) return false;
        negated_wrap = true;
    } else return false;
    LoweredStringOp op = std::move(lowered.string_ops[0]);
    if (!op.has_like_desc || op.op_kind < TENZZA_STR_OP_EQ || op.op_kind > TENZZA_STR_OP_LIKE_MULTI_PERCENT) return false;
    if (op.like_desc.case_insensitive != 0u && PatternHasNonAsciiBytes(op.pattern_storage)) return false;
    if (negated_wrap && !InvertStringPredOpKind(op)) return false;
    const ExprInputColumn &ic = lowered.inputs[0];
    size_t slot = input.columns.size();
    if (ic.is_bound_ref) slot = static_cast<size_t>(ic.ref_index);
    else { auto it = bind_to_slot.find(PackBindingKeyLocal(ic.binding)); if (it != bind_to_slot.end()) slot = it->second; }
    if (slot >= input.columns.size() || input.columns[slot].dtype != TENZZA_DTYPE_VARCHAR || input.columns[slot].host_source) return false;
    CheckNonBinaryCollationInTypeOrThrow(input.columns[slot].logical_type);
    op.like_desc.collation_is_non_binary = 0u; op.SyncPointers();
    slot_out = slot; op_out = std::move(op); return true;
}

inline bool EvalMaskedStringPredsOnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                       const std::vector<LoweredStringOp> &ops,
                                       const DeviceBuffer *in_mask_or_null,
                                       DeviceBuffer &out_mask_io, bool intersect) {
    if (ops.empty() || ops.size() > TENZZA_STRING_MASK_PRED_MAX_OPS || str_col.dtype != TENZZA_DTYPE_VARCHAR || str_col.host_source) return false;
    for (size_t k = 0u; k < ops.size(); ++k)
        if (ops[k].has_like_desc && ops[k].like_desc.case_insensitive != 0u && PatternHasNonAsciiBytes(ops[k].pattern_storage)) return false;
    TenzzaStringEvalPredBitmaskFn fn = GetStringEvalPredBitmaskFn();
    if (fn == nullptr || (IsPrunerTier1Base(state) && str_col.IsStoreRef())) return false;
    CheckNonBinaryCollationInTypeOrThrow(str_col.logical_type);
    const uint64_t n = str_col.row_count, words = BitmaskWordCount(n);
    if (n == 0ULL) { out_mask_io.Reset(); return true; }
    const uint64_t *in_ptr = (in_mask_or_null && !in_mask_or_null->Empty()) ? in_mask_or_null->As<uint64_t>() : nullptr;
    DeviceBuffer fresh_out; uint64_t *out_ptr = nullptr; bool wrote_fresh = false;
    if (intersect && !out_mask_io.Empty() && out_mask_io.IsUnique() && out_mask_io.SizeBytes() >= words * sizeof(uint64_t)) {
        out_ptr = out_mask_io.As<uint64_t>();
    } else {
        fresh_out.Allocate(words * sizeof(uint64_t), state.device_id); out_ptr = fresh_out.As<uint64_t>(); wrote_fresh = true;
        if (intersect && in_ptr == nullptr && !out_mask_io.Empty()) in_ptr = out_mask_io.As<uint64_t>();
    }
    TenzzaLikePatternDesc pats[TENZZA_STRING_MASK_PRED_MAX_OPS];
    TenzzaStringOpDesc op_descs[TENZZA_STRING_MASK_PRED_MAX_OPS];
    const uint32_t num_ops = static_cast<uint32_t>(ops.size());
    for (uint32_t k = 0u; k < num_ops; ++k) {
        pats[k] = ops[k].BuildLikeDesc(); pats[k].collation_is_non_binary = 0u;
        op_descs[k].op_kind = static_cast<int32_t>(ops[k].op_kind); op_descs[k]._pad = 0u; op_descs[k].pattern = &pats[k];
    }
    const TenzzaColumnView str_view = str_col.MakeView();
    const int32_t rc = fn(&str_view, op_descs, num_ops, in_ptr, out_ptr, (!wrote_fresh && intersect) ? 1u : 0u, state.device_id);
    if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) throw NotImplementedException("NON_BINARY_COLLATION: string_eval_pred_bitmask_v1");
    if (rc != TENZZA_STRING_OK) return false;
    if (wrote_fresh) out_mask_io = std::move(fresh_out);
    state.RecordVariant(str_col.IsStoreRef() ? "str.s1_compressed" : "str.s2_flat",
                        str_col.IsStoreRef() ? "filtered_string_contains_count" : "streaming_text_min");
    state.RecordKernelLaunch(1ULL); return true;
}

// 2. Sibling Cheap Fixed Predicate Fusion & Direct-to-Bitmask E3/TinyAlu/E5 (F1)
inline bool IsSafeDirectBitmaskFixedType(const LogicalType &t) { return ast_analysis::IsSafeDirectBitmaskFixedType(t); }
inline bool SameFixedDTypeAndScale(const LogicalType &a, const LogicalType &b) { return ast_analysis::SameFixedDTypeAndScale(a, b); }
inline bool IsSafeDirectBitmaskFixedExpr(const Expression &expr) { return ast_analysis::IsSafeDirectBitmaskFixedExpr(expr); }
inline bool IsCheapFusableFixedPred(const Expression &expr) { return ast_analysis::IsCheapFusableFixedPred(expr); }

inline bool EvalFixedPredsDirectToBitmaskOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                               const std::vector<const Expression *> &preds,
                                               ExprLoweringSite site, DeviceBuffer &bitmask_out,
                                               const DeviceBuffer *in_bits_or_null = nullptr,
                                               uint64_t *popcount_out_or_null = nullptr,
                                               bool *has_popcount_out_or_null = nullptr) {
    if (has_popcount_out_or_null != nullptr) *has_popcount_out_or_null = false;
    if (preds.empty() || input.row_count == 0ULL) return false;
    const bool is_tier1 = IsPrunerTier1Base(state);
    if (is_tier1 && state.forced_variant == "expr.tiny_alu")
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: expr.tiny_alu (disabled by Tier1Base)");
    if (state.forced_variant == "expr.e4_microtile" || state.forced_variant == "expr.e5_jit") return false;
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_vm == nullptr) return false;
    for (size_t i = 0u; i < preds.size(); ++i) if (!preds[i] || !IsSafeDirectBitmaskFixedExpr(*preds[i])) return false;
    unique_ptr<Expression> combined_holder;
    const Expression *root_expr = preds[0];
    if (preds.size() > 1u) {
        auto conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
        conj->children.reserve(preds.size());
        for (size_t i = 0u; i < preds.size(); ++i) conj->children.push_back(preds[i]->Copy());
        combined_holder = std::move(conj); root_expr = combined_holder.get();
    }
    ExprLoweringOptions opts; opts.site = site;
    opts.external_input_types.reserve(input.columns.size());
    for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(*root_expr, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 || lowered.produces_varchar ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL || lowered.inputs.empty() ||
        lowered.program.num_instructions == 0u || lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS ||
        lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) return false;
    std::vector<TenzzaColumnView> in_views; in_views.reserve(lowered.inputs.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i]; idx_t col_idx = input.columns.size();
        if (ic.is_bound_ref) col_idx = ic.ref_index;
        else if (!input.FindColumnByBinding(ic.binding, col_idx)) return false;
        if (col_idx >= input.columns.size()) return false;
        const DeviceColumn &col = input.columns[col_idx];
        if (col.host_source || col.dtype == TENZZA_DTYPE_VARCHAR || col.dtype == TENZZA_DTYPE_I128) return false;
        in_views.push_back(col.MakeView());
    }
    TenzzaExprProgramDesc eff_prog = lowered.program;
    const PhysicalNodePlan *plan = state.active_node_plan;
    if (is_tier1 || (plan != nullptr && plan->set_disable_spec_expr_flag)) eff_prog.flags |= TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS;
    const uint64_t n = input.row_count;
    const uint64_t *in_bits_ptr = (in_bits_or_null != nullptr && !in_bits_or_null->Empty()) ? in_bits_or_null->As<uint64_t>() : nullptr;
    DeviceBuffer bits(BitmaskWordCount(n) * sizeof(uint64_t), state.device_id);
    auto finish_pop = [&](bool precomputed, uint64_t pre_val) {
        bitmask_out = std::move(bits);
        if (popcount_out_or_null != nullptr) {
            if (precomputed) { *popcount_out_or_null = pre_val; if (has_popcount_out_or_null != nullptr) *has_popcount_out_or_null = true; }
            else { const bool ok = ops_detail::TryCountBitmaskSetBitsOnGpu(state, bitmask_out, n, *popcount_out_or_null); if (has_popcount_out_or_null != nullptr) *has_popcount_out_or_null = ok; }
        }
    };
    if (!is_tier1 && state.forced_variant.empty() && HasExprEvalBitmaskSip()) {
        uint64_t sip_pop = 0ULL;
        const int32_t brc = DispatchExprEvalBitmaskSip(eff_prog, &in_views[0], static_cast<uint32_t>(in_views.size()), n, in_bits_ptr,
                                                       nullptr, 0u, bits.As<uint64_t>(), popcount_out_or_null ? &sip_pop : nullptr, state.device_id);
        if (brc == TENZZA_EXPR_OK) { state.RecordVariant("expr.e5_jit", "expression_get"); state.RecordKernelLaunch(1ULL); finish_pop(true, sip_pop); return true; }
        if (brc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) throw OutOfRangeException("Overflow in GPU direct-bitmask predicate evaluation");
    }
    auto make_dst_view = [&]() -> TenzzaColumnView {
        TenzzaColumnView v; std::memset(&v, 0, sizeof(v));
        v.d_valid_bits = bits.As<uint64_t>(); v.row_count = n; v.dtype = TENZZA_DTYPE_BOOL; v.storage_kind = TENZZA_STORAGE_FLAT; return v;
    };
    TenzzaColumnView dst_v = make_dst_view();
    const TenzzaExprEvalTinyAluAccessorFn tiny_fn = GetExprEvalTinyAluFn();
    if (!is_tier1 && tiny_fn != nullptr && (state.forced_variant.empty() || state.forced_variant == "expr.tiny_alu")) {
        const int32_t trc = tiny_fn(&eff_prog, &in_views[0], static_cast<uint32_t>(in_views.size()), in_bits_ptr, &dst_v, state.device_id);
        if (trc == TENZZA_EXPR_OK) { state.RecordVariant("expr.tiny_alu", "expression_get"); state.RecordKernelLaunch(1ULL); finish_pop(false, 0ULL); return true; }
        if (trc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) throw OutOfRangeException("Overflow in GPU direct-bitmask predicate evaluation");
        if (state.forced_variant == "expr.tiny_alu") return false;
        dst_v = make_dst_view();
    }
    const int32_t rc = api.expr_eval_vm(&eff_prog, &in_views[0], static_cast<uint32_t>(in_views.size()), nullptr, 0u, &dst_v, state.device_id);
    if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) throw OutOfRangeException("Overflow in GPU direct-bitmask predicate evaluation");
    if (rc != TENZZA_EXPR_OK) return false;
    state.RecordVariant("expr.e3_bytecode_vm", "expression_get"); state.RecordKernelLaunch(1ULL);
    if (in_bits_ptr != nullptr) { bits = IntersectBitmasksOnGpu(*in_bits_or_null, bits, n, state.device_id); state.RecordKernelLaunch(1ULL); }
    finish_pop(false, 0ULL); return true;
}

// 3. Recursive .tzdb Row-Group ZoneMap Pruning (AND/OR/BETWEEN/IN) + Spans
using ast_analysis::TzdbPruneColMeta;
inline bool PruneTzdbRowGroupsRecursive(const TzdbTableHandle &tz, const std::vector<TzdbPruneColMeta> &cols,
                                        const vector<ColumnBinding> &filter_bindings,
                                        const vector<unique_ptr<Expression>> &all_preds, RowGroupPruneResult &pr_out) {
    return ast_analysis::TryPruneTzdbRowGroupsRecursive(tz, cols, filter_bindings, all_preds, pr_out);
}
inline DeviceBuffer BuildCompactSpanBitmaskOnGpu(const std::vector<std::pair<uint64_t, uint64_t>> &spans,
                                                 uint64_t total_rows, int32_t device_id) {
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
        const uint64_t hi = std::min<uint64_t>(total_rows, lo + len), w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
        const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL), b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
        if (w_lo == w_hi) { const uint32_t w = b_hi - b_lo + 1u; bwords[w_lo] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo); }
        else {
            bwords[w_lo] |= (~0ULL) << b_lo; bwords[w_hi] |= (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
            if (w_hi > w_lo + 1ULL)
                CheckPrimStatus(papi.device_memset(d_words + (w_lo + 1ULL), 0xFF, (w_hi - w_lo - 1ULL) * sizeof(uint64_t), device_id), "BuildCompactSpanBitmaskOnGpu:memset");
        }
    }
    for (auto it = bwords.begin(); it != bwords.end(); ++it) {
        const uint64_t wv = it->second;
        CheckPrimStatus(papi.memcpy_h2d(d_words + it->first, &wv, sizeof(uint64_t), device_id), "BuildCompactSpanBitmaskOnGpu:h2d");
    }
    return bits;
}

// 4. F9 RG Zone-Map Top-K Pruning & Non-Throwing Payload Expression Guards
inline bool IsNonThrowingPayloadExpr(const Expression &expr) {
    return ast_analysis::IsNonThrowingExpr(expr, ast_analysis::NonThrowingProofMode::PAYLOAD_PRUNER);
}
inline size_t PruneUnfilteredTopKRowGroupsByZoneMap(const TzdbTableHandle *tz_or_null, uint32_t ord0_cidx,
                                                    uint64_t target_window, bool descending, bool nulls_first,
                                                    std::vector<RowGroupInfo> &rgs_inout) {
    return ast_analysis::PruneUnfilteredTopKRowGroupsByZoneMap(tz_or_null, ord0_cidx, target_window, descending, nulls_first, rgs_inout);
}
inline bool ExtractTopKKeyInt64(const Value &val, const LogicalType &col_type, bool &is_null_out, int64_t &val_out) {
    return ast_analysis::ExtractTopKKeyInt64(val, col_type, is_null_out, val_out);
}
inline bool BuildRowIdsFromRowGroupsOnGpu(ExecRuntimeState &state, const std::vector<RowGroupInfo> &rgs,
                                          DeviceBuffer &d_ids_out, uint64_t &total_rows_out) {
    d_ids_out.Reset(); total_rows_out = 0ULL;
    std::vector<std::pair<uint64_t, uint64_t>> spans, merged; spans.reserve(rgs.size());
    for (size_t i = 0u; i < rgs.size(); ++i) if (rgs[i].row_count > 0u) spans.push_back(std::make_pair(rgs[i].row_start, static_cast<uint64_t>(rgs[i].row_count)));
    if (spans.empty()) return true;
    std::sort(spans.begin(), spans.end(), [](const std::pair<uint64_t, uint64_t> &a, const std::pair<uint64_t, uint64_t> &b) { return a.first < b.first; });
    uint64_t total = 0ULL;
    for (size_t i = 0u; i < spans.size(); ++i) {
        if (!merged.empty() && merged.back().first + merged.back().second == spans[i].first) merged.back().second += spans[i].second;
        else merged.push_back(spans[i]);
        total += spans[i].second;
    }
    if (total == 0ULL || total > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (merged.size() == 1u) { d_ids_out = MakeArangeI32OnGpu(static_cast<int64_t>(merged[0].first), merged[0].second, state.device_id); state.RecordKernelLaunch(1ULL); total_rows_out = merged[0].second; return true; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.fill_spans_u32 != nullptr && merged.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        std::vector<uint32_t> h_st(merged.size()), h_off(merged.size()), h_ln(merged.size()); uint64_t run = 0ULL;
        for (size_t s = 0u; s < merged.size(); ++s) { h_st[s] = static_cast<uint32_t>(merged[s].first); h_off[s] = static_cast<uint32_t>(run); h_ln[s] = static_cast<uint32_t>(merged[s].second); run += merged[s].second; }
        d_ids_out.Allocate(run * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.fill_spans_u32(&h_st[0], &h_off[0], &h_ln[0], static_cast<uint32_t>(merged.size()), run, d_ids_out.As<uint32_t>(), state.device_id), "BuildRowIdsFromRowGroupsOnGpu:fill_spans_u32");
        state.RecordKernelLaunch(1ULL); total_rows_out = run; return true;
    }
    std::vector<uint32_t> h_ids; h_ids.reserve(static_cast<size_t>(total));
    for (size_t s = 0u; s < merged.size(); ++s) for (uint32_t k = 0u; k < static_cast<uint32_t>(merged[s].second); ++k) h_ids.push_back(static_cast<uint32_t>(merged[s].first) + k);
    d_ids_out.Allocate(static_cast<uint64_t>(h_ids.size()) * sizeof(uint32_t), state.device_id);
    d_ids_out.CopyFromHost(&h_ids[0], static_cast<uint64_t>(h_ids.size()) * sizeof(uint32_t));
    total_rows_out = static_cast<uint64_t>(h_ids.size()); return true;
}

} // namespace pruner_helpers
} // namespace tenzza
} // namespace duckdb
