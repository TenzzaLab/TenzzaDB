// SPDX-License-Identifier: Apache-2.0
// Direct 2-column VARCHAR comparison (zero-decompression VARCHAR_NATIVE_REF),
// UTF-8 `_`-wildcard LIKE routing, and chunked wide-VARCHAR Filter-to-bitmask.
// Strict -std=c++11; ZERO static estimates (SC-19b); ZERO non-alias Try* decls (SC-19a).
#pragma once

#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/bitmask_filter_tree.hpp"
#include "tenzza_string_api.h"

#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline bool ResolveDirectColIdxForVarcharCmp(const DeviceTable &input, const Expression &expr, size_t &slot_out) {
    size_t ci = 0u;
    if (!fused_stage_op::ResolveBoundColSlot(input, expr, ci)) return false;
    const DeviceColumn &col = input.columns[ci];
    if (col.dtype != TENZZA_DTYPE_VARCHAR || col.host_source ||
        (!col.IsFlat() && !(col.IsDirectStoreRef() && col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF))) return false;
    slot_out = ci; return true;
}

inline bool PrepareDirect2ColVarcharCmp(const ExecRuntimeState &state, const DeviceTable &input,
                                        const Expression &expr, TenzzaExprProgramDesc &prog_out,
                                        TenzzaColumnView in_views[2]) {
    if ((!state.forced_variant.empty() && state.forced_variant != "expr.e3_bytecode_vm") ||
        expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON || expr.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.expr_eval_vm == nullptr) return false;
    const auto &cmp = expr.Cast<BoundComparisonExpression>();
    if (!cmp.left || !cmp.right || cmp.left->return_type.id() != LogicalTypeId::VARCHAR ||
        cmp.right->return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationOrThrow(*cmp.left); CheckNonBinaryCollationOrThrow(*cmp.right);
    size_t lhs_slot = 0u, rhs_slot = 0u;
    if (!ResolveDirectColIdxForVarcharCmp(input, *cmp.left, lhs_slot) ||
        !ResolveDirectColIdxForVarcharCmp(input, *cmp.right, rhs_slot)) return false;
    const DeviceColumn &c0 = input.columns[lhs_slot], &c1 = input.columns[rhs_slot];
    if (!c0.IsDirectStoreRef() && !c1.IsDirectStoreRef()) return false;
    uint8_t vm_op = 0u;
    switch (cmp.GetExpressionType()) {
    case ExpressionType::COMPARE_EQUAL: vm_op = TENZZA_EOP_EQUAL; break;
    case ExpressionType::COMPARE_NOTEQUAL: vm_op = TENZZA_EOP_NOT_EQUAL; break;
    case ExpressionType::COMPARE_LESSTHAN: vm_op = TENZZA_EOP_LESS_THAN; break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: vm_op = TENZZA_EOP_LESS_THAN_OR_EQUAL; break;
    case ExpressionType::COMPARE_GREATERTHAN: vm_op = TENZZA_EOP_GREATER_THAN; break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: vm_op = TENZZA_EOP_GREATER_THAN_OR_EQUAL; break;
    case ExpressionType::COMPARE_DISTINCT_FROM: vm_op = TENZZA_EOP_IS_DISTINCT_FROM; break;
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM: vm_op = TENZZA_EOP_IS_NOT_DISTINCT_FROM; break;
    default: return false;
    }
    fused_stage_op::ExprProgBuilder pb(2u, TENZZA_DTYPE_BOOL);
    pb.Col(0u, 0u, TENZZA_DTYPE_VARCHAR); pb.Col(1u, 1u, TENZZA_DTYPE_VARCHAR);
    pb.Emit(vm_op, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    prog_out = pb.prog; in_views[0] = c0.MakeView(); in_views[1] = c1.MakeView();
    return true;
}

inline bool EvalDirect2ColVarcharCmpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &expr, DeviceColumn &out_col) {
    TenzzaExprProgramDesc prog; TenzzaColumnView in_views[2];
    if (!PrepareDirect2ColVarcharCmp(state, input, expr, prog, in_views)) return false;
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, input.row_count, 0ULL, true, state.device_id);
    TenzzaColumnView dv = dst.MakeMutableView();
    if (GetStringExprEngineApi().expr_eval_vm(&prog, in_views, 2u, nullptr, 0u, &dv, state.device_id) != TENZZA_EXPR_OK) return false;
    dst.row_count = dv.row_count; dst.has_nulls = (dv.has_nulls != 0u);
    state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm"); state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst); return true;
}

inline bool EvalDirect2ColVarcharCmpBitmaskOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                 const vector<unique_ptr<Expression>> &preds,
                                                 DeviceBuffer &out_bits) {
    if (preds.size() != 1u || !preds[0]) return false;
    TenzzaExprProgramDesc prog; TenzzaColumnView in_views[2];
    if (!PrepareDirect2ColVarcharCmp(state, input, *preds[0], prog, in_views)) return false;
    DeviceBuffer bits(std::max<uint64_t>(1ULL, BitmaskWordCount(input.row_count)) * sizeof(uint64_t), state.device_id);
    TenzzaColumnView dv{}; dv.dtype = TENZZA_DTYPE_BOOL; dv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.row_count = input.row_count; dv.d_valid_bits = bits.As<uint64_t>();
    if (GetStringExprEngineApi().expr_eval_vm(&prog, in_views, 2u, nullptr, 0u, &dv, state.device_id) != TENZZA_EXPR_OK) return false;
    state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm"); state.RecordKernelLaunch(1ULL);
    out_bits = std::move(bits); return true;
}

inline bool EvalUtf8WildcardLikeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                      const Expression &expr, ExprLoweringSite site, DeviceColumn &out_col) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN || !sapi.library_loaded || !sapi.string_eval_compressed) return false;
    bool outer_not = false; const Expression *inner = &expr;
    if (inner->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const auto &op = inner->Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::OPERATOR_NOT && op.children.size() == 1u && op.children[0]) {
            outer_not = true; inner = op.children[0].get();
        }
    }
    if (inner->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = inner->Cast<BoundFunctionExpression>();
    const std::string ln = CanonicalFuncName(fn);
    static const struct { const char *n; bool ci, neg, esc; } kLikeFns[] = {
        {"~~", false, false, false}, {"!~~", false, true, false}, {"~~*", true, false, false}, {"!~~*", true, true, false},
        {"like_escape", false, false, true}, {"not_like_escape", false, true, true},
        {"ilike_escape", true, false, true}, {"not_ilike_escape", true, true, true}};
    int fi = -1;
    for (int i = 0; i < 8; ++i) if (ln == kLikeFns[i].n) { fi = i; break; }
    if (fi < 0) return false;
    const bool case_ins = kLikeFns[fi].ci, neg = kLikeFns[fi].neg ^ outer_not, has_esc = kLikeFns[fi].esc;
    if (fn.children.size() < (has_esc ? 3u : 2u) || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &pv = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (pv.IsNull() || pv.type().id() != LogicalTypeId::VARCHAR) return false;
    const std::string pat = StringValue::Get(pv);
    char esc_ch = '\0';
    if (has_esc) {
        if (!fn.children[2] || fn.children[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &ev = fn.children[2]->Cast<BoundConstantExpression>().value;
        if (ev.IsNull() || ev.type().id() != LogicalTypeId::VARCHAR) return false;
        const std::string es = StringValue::Get(ev); if (es.size() > 1u) return false;
        if (es.size() == 1u) esc_ch = es[0];
    }
    struct LikeTok { uint8_t ch; bool pct, under; };
    std::vector<LikeTok> toks; toks.reserve(pat.size()); bool any_under = false, non_ascii = false;
    for (size_t i = 0u; i < pat.size();) {
        if (static_cast<unsigned char>(pat[i]) >= 0x80u) non_ascii = true;
        if (esc_ch != '\0' && pat[i] == esc_ch) {
            if (i + 1u >= pat.size()) return false;
            if (static_cast<unsigned char>(pat[i + 1u]) >= 0x80u) non_ascii = true;
            toks.push_back(LikeTok{static_cast<uint8_t>(pat[i + 1u]), false, false}); i += 2u;
        } else {
            const bool u = (pat[i] == '_'); any_under = any_under || u;
            toks.push_back(LikeTok{static_cast<uint8_t>(pat[i]), pat[i] == '%', u}); ++i;
        }
    }
    if (!any_under || (case_ins && non_ascii)) return false;
    CheckNonBinaryCollationOrThrow(*fn.children[0]);

    const FusedStageOp stage_op(state);
    const auto sp = stage_op.ResolveStringPolicy();
    DeviceColumn str_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (str_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (str_col.IsIndexedStoreRef() || str_col.IsTransientDict() || (sp.tier1_bounded_chunking && str_col.IsStoreRef()))
        EnsureFlatOnGpu(str_col, state.device_id);

    TenzzaLikePatternDesc ldesc{};
    ldesc.negated = neg ? 1u : 0u; ldesc.case_insensitive = case_ins ? 1u : 0u;
    ldesc.anchored_start = (!toks.empty() && toks.front().pct) ? 0u : 1u;
    ldesc.anchored_end = (!toks.empty() && toks.back().pct) ? 0u : 1u;
    std::vector<uint8_t> pat_bytes, wc_bytes; pat_bytes.reserve(toks.size()); wc_bytes.reserve(toks.size());
    uint32_t segs = 0u;
    for (size_t pos = 0u; pos < toks.size();) {
        while (pos < toks.size() && toks[pos].pct) ++pos;
        if (pos >= toks.size()) break;
        size_t end = pos; while (end < toks.size() && !toks[end].pct) ++end;
        if (segs >= TENZZA_STRING_LIKE_MAX_SEGMENTS) return false;
        ldesc.seg_offsets[segs] = static_cast<uint32_t>(pat_bytes.size());
        ldesc.seg_lengths[segs] = static_cast<uint32_t>(end - pos);
        for (size_t k = pos; k < end; ++k) { pat_bytes.push_back(toks[k].ch); wc_bytes.push_back(toks[k].under ? 1u : 0u); }
        ++segs; pos = end;
    }
    ldesc.num_segments = segs; ldesc.total_pattern_bytes = static_cast<uint32_t>(pat_bytes.size());
    ldesc.pattern_bytes = pat_bytes.empty() ? nullptr : pat_bytes.data();
    ldesc.wildcard_mask = wc_bytes.empty() ? nullptr : wc_bytes.data();

    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, str_col.row_count, 0ULL, true, state.device_id);
    const TenzzaColumnView sv = str_col.MakeView(); TenzzaColumnView dv = dst.MakeMutableView();
    const auto eval_fn = (str_col.IsStoreRef() || !sapi.string_eval_flat) ? sapi.string_eval_compressed : sapi.string_eval_flat;
    if (eval_fn(&sv, TENZZA_STR_OP_LIKE_MULTI_PERCENT, &ldesc, nullptr, &dv, state.device_id) != TENZZA_STRING_OK) return false;
    dst.row_count = dv.row_count; dst.has_nulls = (dv.has_nulls != 0u);
    state.RecordKernelLaunch(1ULL); out_col = std::move(dst); return true;
}

inline bool EvalChunkedVarcharFilterToBitmask(ExecRuntimeState &state, const DeviceTable &input,
                                              const vector<unique_ptr<Expression>> &preds, DeviceBuffer &out_bits) {
    if (input.row_count <= plan::MemoryBoundedPolicy::kProactiveChunkRowThreshold || preds.empty() ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    const FusedStageOp stage_op(state);
    const auto sp = stage_op.ResolveStringPolicy();
    std::vector<uint8_t> used(input.columns.size(), 0u); bool any_xform = false;
    for (size_t i = 0u; i < preds.size(); ++i) {
        if (!preds[i]) continue;
        if (preds[i]->IsVolatile() || preds[i]->HasSubquery() || ExprContainsErrorFunction(*preds[i])) return false;
        fused_stage_op::CollectExprColRefs(input, *preds[i], used);
        any_xform = any_xform || ExprHasComputedVarcharTransform(*preds[i], !sp.tier1_bounded_chunking, sp.tier1_bounded_chunking);
    }
    bool any_vref = false;
    for (size_t c = 0u; c < input.columns.size(); ++c)
        if (used[c] && input.columns[c].dtype == TENZZA_DTYPE_VARCHAR && input.columns[c].IsStoreRef()) { any_vref = true; break; }
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = (headroom != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const bool tight_vram = hr_known && headroom < plan::MemoryBoundedPolicy::kTightHeadroom4GiB;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!any_vref || (!sp.tier1_bounded_chunking && !any_xform && !tight_vram) ||
        !papi.library_loaded || !papi.elementwise_where) return false;

    const uint64_t init_chunk =
        (hr_known && headroom == 0ULL)
            ? plan::MemoryBoundedPolicy::kMinChunkRows
            : std::min<uint64_t>(2097152ULL, plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(headroom, input.row_count));
    ScopedStoreRefPinGuard pin_guard(input, used);
    DeviceColumn membership;
    if (sp.allow_transient_dict && preds.size() == 1u && preds[0] && EvalDictCaseIn(state, input, *preds[0], ExprLoweringSite::WHERE_FILTER, membership)) {
        out_bits = PackBoolColumnToBitmaskOnGpu(membership, state.device_id);
        if (input.has_filter_bitmask) out_bits = IntersectBitmasksOnGpu(input.filter_bitmask, out_bits, input.row_count, state.device_id);
        return true;
    }
    const TenzzaStringEvalPredBitmaskFn mask_fn = GetStringEvalPredBitmaskFn();
    bool use_direct_flat_mask = (mask_fn != nullptr) && !preds.empty() &&
                                preds.size() <= TENZZA_STRING_MASK_PRED_MAX_OPS &&
                                (state.forced_variant.empty() || state.forced_variant == "str.s2_flat");
    size_t direct_slot = 0u;
    std::vector<LoweredStringOp> direct_ops;
    TenzzaLikePatternDesc direct_pats[TENZZA_STRING_MASK_PRED_MAX_OPS];
    TenzzaStringOpDesc direct_descs[TENZZA_STRING_MASK_PRED_MAX_OPS];
    if (use_direct_flat_mask) {
        std::unordered_map<uint64_t, size_t> b2s;
        std::vector<LogicalType> ts;
        std::vector<uint8_t> el;
        ts.reserve(input.columns.size());
        el.reserve(input.columns.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) {
            if (c < input.bindings.size()) b2s[ast_analysis::PackBindingKey(input.bindings[c])] = c;
            ts.push_back(input.columns[c].logical_type);
            el.push_back((!input.columns[c].host_source && !input.columns[c].IsIndexedStoreRef() &&
                          input.columns[c].dtype == TENZZA_DTYPE_VARCHAR) ? 1u : 0u);
        }
        direct_ops.reserve(preds.size());
        for (size_t i = 0u; i < preds.size(); ++i) {
            size_t slot_i = 0u;
            LoweredStringOp op_i;
            if (!preds[i] ||
                !bitmask_filter::ExtractDirectStringPredOpAst(*preds[i], ts, b2s, el, slot_i, op_i) ||
                op_i.has_wildcard ||
                (op_i.has_like_desc && op_i.like_desc.case_insensitive != 0u &&
                 bitmask_filter::PatternHasNonAsciiBytesAst(op_i.pattern_storage))) {
                use_direct_flat_mask = false;
                break;
            }
            if (i == 0u) direct_slot = slot_i;
            else if (slot_i != direct_slot) { use_direct_flat_mask = false; break; }
            direct_ops.push_back(std::move(op_i));
        }
        if (use_direct_flat_mask) {
            CheckNonBinaryCollationInTypeOrThrow(input.columns[direct_slot].logical_type);
            for (size_t k = 0u; k < direct_ops.size(); ++k) {
                direct_pats[k] = direct_ops[k].BuildLikeDesc();
                direct_pats[k].collation_is_non_binary = 0u;
                direct_descs[k].op_kind = static_cast<int32_t>(direct_ops[k].op_kind);
                direct_descs[k]._pad = 0u;
                direct_descs[k].pattern = &direct_pats[k];
            }
        }
    }
    DeviceBuffer combined_bits(BitmaskWordCount(input.row_count) * sizeof(uint64_t), state.device_id);
    stage_op.ExecuteChunked(
        input.row_count, init_chunk, plan::MemoryBoundedPolicy::kMinChunkRows, 64ULL,
        "chunked_varchar_filter_bitmask", [&](uint64_t pos, uint64_t cur_n) {
            DeviceBuffer d_arange = MakeArangeI32OnGpu(static_cast<int64_t>(pos), cur_n, state.device_id);
            DeviceTable chunk = fused_stage_op::GatherCompactTableSubset(input, used, d_arange.As<int32_t>(), cur_n, true, state.device_id);
            if (use_direct_flat_mask && direct_slot < chunk.columns.size() &&
                chunk.columns[direct_slot].IsFlat()) {
                const TenzzaColumnView sv = chunk.columns[direct_slot].MakeView();
                const uint64_t *in_m = (input.has_filter_bitmask && !input.filter_bitmask.Empty())
                                           ? (input.filter_bitmask.As<uint64_t>() + (pos >> 6u))
                                           : nullptr;
                const int32_t rc = mask_fn(&sv, direct_descs, static_cast<uint32_t>(direct_ops.size()),
                                           in_m, combined_bits.As<uint64_t>() + (pos >> 6u), 0u,
                                           state.device_id);
                if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION)
                    throw NotImplementedException("NON_BINARY_COLLATION: string_eval_pred_bitmask_flat");
                if (rc == TENZZA_STRING_OK) {
                    chunk = DeviceTable();
                    state.RecordVariant("str.s2_flat", "streaming_text_min");
                    state.RecordKernelLaunch(1ULL);
                    return;
                }
            }
            DeviceColumn pred_c;
            if (!(preds.size() == 1u && preds[0] && EvalUtf8WildcardLikeOnGpu(state, chunk, *preds[0], ExprLoweringSite::WHERE_FILTER, pred_c)))
                pred_c = EvaluateConjunctionOnGpu(state, chunk, preds, ExprLoweringSite::WHERE_FILTER);
            chunk = DeviceTable();
            gpu_micro::EnsureFlatIfRef(pred_c, state.device_id);
            DeviceBuffer chunk_bits = PackBoolColumnToBitmaskOnGpu(pred_c, state.device_id);
            CheckPrimStatus(DeviceMemcpyD2D(papi, combined_bits.As<uint64_t>() + (pos >> 6u), chunk_bits.As<uint64_t>(),
                                            BitmaskWordCount(cur_n) * sizeof(uint64_t), state.device_id),
                            "EvalChunkedVarcharFilterToBitmask:memcpy_d2d");
        });
    if (input.has_filter_bitmask) {
        out_bits = IntersectBitmasksOnGpu(input.filter_bitmask, combined_bits, input.row_count, state.device_id);
        state.RecordKernelLaunch(1ULL);
    } else out_bits = std::move(combined_bits);
    if (!sp.tier1_bounded_chunking && !any_xform && tight_vram) {
        const uint32_t sid = stage_op.Context().plan ? stage_op.Context().plan->pipeline_stage_id : 0u;
        fused_stage_op::EmitFusedAqeTrigger(state.profiler, sid, "LiveVramHeadroom",
                                            "WholeVarcharFilter", "ChunkedVarcharFilter",
                                            input.row_count, input.row_count,
                                            "chunked_varchar_filter headroom=" + std::to_string(headroom) +
                                                " init_chunk=" + std::to_string(init_chunk));
    }
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
