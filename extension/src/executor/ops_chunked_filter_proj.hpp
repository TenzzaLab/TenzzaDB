// SPDX-License-Identifier: Apache-2.0
// Direct 2-column VARCHAR comparison dispatch (zero-decompression VARCHAR_NATIVE_REF),
// UTF-8 `_`-wildcard LIKE routing for flat/computed strings, and memory-bounded chunked
// wide-VARCHAR Filter-to-bitmask streaming via fused_stage_op + AqeOverflowRetry.
// Strict -std=c++11.
#pragma once

#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_internal.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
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
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline bool ResolveDirectColIdxForVarcharCmp(const DeviceTable &input, const Expression &expr,
                                             size_t &slot_out) {
    size_t ci = 0u;
    if (!fused_stage_op::ResolveBoundColSlot(input, expr, ci)) return false;
    const DeviceColumn &col = input.columns[ci];
    if (col.dtype != TENZZA_DTYPE_VARCHAR || col.host_source) return false;
    if (!col.IsFlat() &&
        !(col.IsDirectStoreRef() && col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        return false;
    }
    slot_out = ci;
    return true;
}

inline bool MatchDirect2ColVarcharCmp(const DeviceTable &input, const Expression &expr,
                                      size_t &lhs_slot, size_t &rhs_slot, uint8_t &vm_op_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON ||
        expr.return_type.id() != LogicalTypeId::BOOLEAN) {
        return false;
    }
    const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
    if (!cmp.left || !cmp.right || cmp.left->return_type.id() != LogicalTypeId::VARCHAR ||
        cmp.right->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    CheckNonBinaryCollationOrThrow(*cmp.left);
    CheckNonBinaryCollationOrThrow(*cmp.right);
    if (!ResolveDirectColIdxForVarcharCmp(input, *cmp.left, lhs_slot) ||
        !ResolveDirectColIdxForVarcharCmp(input, *cmp.right, rhs_slot)) {
        return false;
    }
    switch (cmp.GetExpressionType()) {
    case ExpressionType::COMPARE_EQUAL: vm_op_out = TENZZA_EOP_EQUAL; break;
    case ExpressionType::COMPARE_NOTEQUAL: vm_op_out = TENZZA_EOP_NOT_EQUAL; break;
    case ExpressionType::COMPARE_LESSTHAN: vm_op_out = TENZZA_EOP_LESS_THAN; break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: vm_op_out = TENZZA_EOP_LESS_THAN_OR_EQUAL; break;
    case ExpressionType::COMPARE_GREATERTHAN: vm_op_out = TENZZA_EOP_GREATER_THAN; break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        vm_op_out = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
        break;
    case ExpressionType::COMPARE_DISTINCT_FROM: vm_op_out = TENZZA_EOP_IS_DISTINCT_FROM; break;
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
        vm_op_out = TENZZA_EOP_IS_NOT_DISTINCT_FROM;
        break;
    default: return false;
    }
    return true;
}

inline bool PrepareDirect2ColVarcharCmp(const ExecRuntimeState &state, const DeviceTable &input,
                                        const Expression &expr, TenzzaExprProgramDesc &prog_out,
                                        TenzzaColumnView in_views[2]) {
    if (!state.forced_variant.empty() && state.forced_variant != "expr.e3_bytecode_vm") {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.expr_eval_vm == nullptr) return false;
    size_t lhs_slot = 0u, rhs_slot = 0u;
    uint8_t vm_op = 0u;
    if (!MatchDirect2ColVarcharCmp(input, expr, lhs_slot, rhs_slot, vm_op)) return false;
    const DeviceColumn &c0 = input.columns[lhs_slot];
    const DeviceColumn &c1 = input.columns[rhs_slot];
    if (!c0.IsDirectStoreRef() && !c1.IsDirectStoreRef()) return false;

    fused_stage_op::ExprProgBuilder pb(2u, TENZZA_DTYPE_BOOL);
    pb.Col(0u, 0u, TENZZA_DTYPE_VARCHAR);
    pb.Col(1u, 1u, TENZZA_DTYPE_VARCHAR);
    pb.Emit(vm_op, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    prog_out = pb.prog;
    in_views[0] = c0.MakeView();
    in_views[1] = c1.MakeView();
    return true;
}

inline bool TryEvalDirect2ColVarcharCmpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const Expression &expr, DeviceColumn &out_col) {
    TenzzaExprProgramDesc prog;
    TenzzaColumnView in_views[2];
    if (!PrepareDirect2ColVarcharCmp(state, input, expr, prog, in_views)) return false;
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                            input.row_count, 0ULL, true, state.device_id);
    TenzzaColumnView dv = dst.MakeMutableView();
    if (GetStringExprEngineApi().expr_eval_vm(&prog, in_views, 2u, nullptr, 0u, &dv,
                                              state.device_id) != TENZZA_EXPR_OK) {
        return false;
    }
    dst.row_count = dv.row_count;
    dst.has_nulls = (dv.has_nulls != 0u);
    state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

inline bool TryEvalDirect2ColVarcharCmpBitmaskOnGpu(ExecRuntimeState &state,
                                                    const DeviceTable &input,
                                                    const vector<unique_ptr<Expression>> &preds,
                                                    DeviceBuffer &out_bits) {
    if (preds.size() != 1u || !preds[0]) return false;
    TenzzaExprProgramDesc prog;
    TenzzaColumnView in_views[2];
    if (!PrepareDirect2ColVarcharCmp(state, input, *preds[0], prog, in_views)) return false;
    const uint64_t words = BitmaskWordCount(input.row_count);
    DeviceBuffer bits(std::max<uint64_t>(1ULL, words) * sizeof(uint64_t), state.device_id);
    TenzzaColumnView dv;
    std::memset(&dv, 0, sizeof(dv));
    dv.dtype = TENZZA_DTYPE_BOOL;
    dv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.row_count = input.row_count;
    dv.d_valid_bits = bits.As<uint64_t>();
    if (GetStringExprEngineApi().expr_eval_vm(&prog, in_views, 2u, nullptr, 0u, &dv,
                                              state.device_id) != TENZZA_EXPR_OK) {
        return false;
    }
    state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm");
    state.RecordKernelLaunch(1ULL);
    out_bits = std::move(bits);
    return true;
}

inline bool PatternContainsUnescapedUnderscore(const std::string &pat, char escape_char) {
    for (size_t i = 0u; i < pat.size(); ++i) {
        if (escape_char != '\0' && pat[i] == escape_char && i + 1u < pat.size()) {
            ++i;
            continue;
        }
        if (pat[i] == '_') return true;
    }
    return false;
}

// Routes any LIKE / ASCII-ILIKE with `_` wildcard directly to `tenzza_string_eval_compressed`
// / `tenzza_string_eval_flat` for exact UTF-8 codepoint wildcard matching.
inline bool TryEvalUtf8WildcardLikeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                         const Expression &expr, ExprLoweringSite site,
                                         DeviceColumn &out_col) {
    if (expr.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_eval_compressed == nullptr) return false;

    bool outer_not = false;
    const Expression *inner = &expr;
    if (inner->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        const BoundOperatorExpression &op = inner->Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::OPERATOR_NOT && op.children.size() == 1u &&
            op.children[0]) {
            outer_not = true;
            inner = op.children[0].get();
        }
    }
    if (inner->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = inner->Cast<BoundFunctionExpression>();
    const std::string ln = CanonicalFuncName(fn);
    bool case_ins = false, neg = false, has_escape_arg = false;
    if (ln == "~~") {
    } else if (ln == "!~~") {
        neg = true;
    } else if (ln == "~~*") {
        case_ins = true;
    } else if (ln == "!~~*") {
        case_ins = true;
        neg = true;
    } else if (ln == "like_escape") {
        has_escape_arg = true;
    } else if (ln == "not_like_escape") {
        neg = true;
        has_escape_arg = true;
    } else if (ln == "ilike_escape") {
        case_ins = true;
        has_escape_arg = true;
    } else if (ln == "not_ilike_escape") {
        case_ins = true;
        neg = true;
        has_escape_arg = true;
    } else {
        return false;
    }
    if (outer_not) neg = !neg;
    const size_t min_args = has_escape_arg ? 3u : 2u;
    if (fn.children.size() < min_args || !fn.children[0] || !fn.children[1] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const Value &pv = fn.children[1]->Cast<BoundConstantExpression>().value;
    if (pv.IsNull() || pv.type().id() != LogicalTypeId::VARCHAR) return false;
    const std::string pat = StringValue::Get(pv);
    char esc_ch = '\0';
    if (has_escape_arg) {
        if (!fn.children[2] ||
            fn.children[2]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            return false;
        }
        const Value &ev = fn.children[2]->Cast<BoundConstantExpression>().value;
        if (ev.IsNull() || ev.type().id() != LogicalTypeId::VARCHAR) return false;
        const std::string es = StringValue::Get(ev);
        if (es.size() > 1u) return false;
        if (es.size() == 1u) esc_ch = es[0];
    }
    if (!PatternContainsUnescapedUnderscore(pat, esc_ch)) return false;
    if (case_ins && PatternHasNonAsciiBytes(pat)) return false;
    CheckNonBinaryCollationOrThrow(*fn.children[0]);

    const fused_stage_op::FusedStageExecContext ctx(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(ctx);
    DeviceColumn str_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (str_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (str_col.IsIndexedStoreRef() || str_col.IsTransientDict() ||
        (sp.tier1_bounded_chunking && str_col.IsStoreRef())) {
        EnsureFlatOnGpu(str_col, state.device_id);
    }

    struct LikeTok {
        uint8_t ch;
        bool is_pct;
        bool is_under;
    };
    std::vector<LikeTok> toks;
    toks.reserve(pat.size());
    for (size_t i = 0u; i < pat.size();) {
        if (esc_ch != '\0' && pat[i] == esc_ch) {
            if (i + 1u >= pat.size()) return false;
            toks.push_back(LikeTok{static_cast<uint8_t>(pat[i + 1u]), false, false});
            i += 2u;
        } else {
            toks.push_back(LikeTok{static_cast<uint8_t>(pat[i]), pat[i] == '%', pat[i] == '_'});
            ++i;
        }
    }
    TenzzaLikePatternDesc ldesc;
    std::memset(&ldesc, 0, sizeof(ldesc));
    ldesc.negated = neg ? 1u : 0u;
    ldesc.case_insensitive = case_ins ? 1u : 0u;
    ldesc.anchored_start = (!toks.empty() && toks.front().is_pct) ? 0u : 1u;
    ldesc.anchored_end = (!toks.empty() && toks.back().is_pct) ? 0u : 1u;
    std::vector<uint8_t> pat_bytes, wc_bytes;
    pat_bytes.reserve(toks.size());
    wc_bytes.reserve(toks.size());
    uint32_t segs = 0u;
    for (size_t pos = 0u; pos < toks.size();) {
        while (pos < toks.size() && toks[pos].is_pct) ++pos;
        if (pos >= toks.size()) break;
        size_t end = pos;
        while (end < toks.size() && !toks[end].is_pct) ++end;
        if (segs >= TENZZA_STRING_LIKE_MAX_SEGMENTS) return false;
        ldesc.seg_offsets[segs] = static_cast<uint32_t>(pat_bytes.size());
        ldesc.seg_lengths[segs] = static_cast<uint32_t>(end - pos);
        for (size_t k = pos; k < end; ++k) {
            pat_bytes.push_back(toks[k].ch);
            wc_bytes.push_back(toks[k].is_under ? 1u : 0u);
        }
        ++segs;
        pos = end;
    }
    ldesc.num_segments = segs;
    ldesc.total_pattern_bytes = static_cast<uint32_t>(pat_bytes.size());
    ldesc.pattern_bytes = pat_bytes.empty() ? nullptr : pat_bytes.data();
    ldesc.wildcard_mask = wc_bytes.empty() ? nullptr : wc_bytes.data();

    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                            str_col.row_count, 0ULL, true, state.device_id);
    const TenzzaColumnView sv = str_col.MakeView();
    TenzzaColumnView dv = dst.MakeMutableView();
    const int32_t rc = (str_col.IsStoreRef() || sapi.string_eval_flat == nullptr)
        ? sapi.string_eval_compressed(&sv, TENZZA_STR_OP_LIKE_MULTI_PERCENT, &ldesc, nullptr, &dv,
                                      state.device_id)
        : sapi.string_eval_flat(&sv, TENZZA_STR_OP_LIKE_MULTI_PERCENT, &ldesc, nullptr, &dv,
                                state.device_id);
    if (rc != TENZZA_STRING_OK) return false;
    dst.row_count = dv.row_count;
    dst.has_nulls = (dv.has_nulls != 0u);
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

// Streams wide-VARCHAR WHERE filter evaluation in bounded 64-row-aligned chunks directly into
// a compact output bitmask via fused_stage_op::StreamChunkedRowsWithOverflowRetry.
inline bool TryEvalChunkedVarcharFilterToBitmask(ExecRuntimeState &state, const DeviceTable &input,
                                                 const vector<unique_ptr<Expression>> &preds,
                                                 DeviceBuffer &out_bits) {
    if (input.row_count <= plan::MemoryBoundedPolicy::kProactiveChunkRowThreshold ||
        preds.empty() ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    const fused_stage_op::FusedStageExecContext ctx(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(ctx);
    std::vector<uint8_t> used(input.columns.size(), 0u);
    bool any_xform = false;
    for (size_t i = 0u; i < preds.size(); ++i) {
        if (!preds[i]) continue;
        if (preds[i]->IsVolatile() || preds[i]->HasSubquery() ||
            ExprContainsErrorFunction(*preds[i])) {
            return false;
        }
        fused_stage_op::CollectExprColRefs(input, *preds[i], used);
        if (ExprHasComputedVarcharTransform(*preds[i], !sp.tier1_bounded_chunking,
                                            sp.tier1_bounded_chunking)) {
            any_xform = true;
        }
    }
    bool any_vref_used = false;
    for (size_t c = 0u; c < input.columns.size(); ++c) {
        if (used[c] != 0u && input.columns[c].dtype == TENZZA_DTYPE_VARCHAR &&
            input.columns[c].IsStoreRef()) {
            any_vref_used = true;
            break;
        }
    }
    if (!any_vref_used) return false;
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!sp.tier1_bounded_chunking && !any_xform &&
        headroom >= plan::MemoryBoundedPolicy::kTightHeadroom4GiB) {
        return false;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.elementwise_where == nullptr) return false;

    const uint64_t init_chunk = std::min<uint64_t>(
        2097152ULL, plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(headroom, input.row_count));
    const uint64_t total_words = BitmaskWordCount(input.row_count);
    DeviceBuffer combined_bits(total_words * sizeof(uint64_t), state.device_id);

    fused_stage_op::StreamChunkedRowsWithOverflowRetry(
        ctx, input.row_count, init_chunk, plan::MemoryBoundedPolicy::kMinChunkRows, 64ULL,
        "chunked_varchar_filter_bitmask", [&](uint64_t pos, uint64_t cur_n) {
            DeviceBuffer d_arange =
                MakeArangeI32OnGpu(static_cast<int64_t>(pos), cur_n, state.device_id);
            DeviceTable chunk = fused_stage_op::GatherCompactTableSubset(
                input, used, d_arange.As<int32_t>(), cur_n, true, state.device_id);
            DeviceColumn pred_c;
            if (!(preds.size() == 1u && preds[0] &&
                  TryEvalUtf8WildcardLikeOnGpu(state, chunk, *preds[0],
                                               ExprLoweringSite::WHERE_FILTER, pred_c))) {
                pred_c = EvaluateConjunctionOnGpu(state, chunk, preds,
                                                  ExprLoweringSite::WHERE_FILTER);
            }
            chunk = DeviceTable();
            if (pred_c.IsStoreRef()) EnsureFlatOnGpu(pred_c, state.device_id);
            DeviceBuffer chunk_bits = PackBoolColumnToBitmaskOnGpu(pred_c, state.device_id);
            pred_c = DeviceColumn();
            CheckPrimStatus(
                DeviceMemcpyD2D(papi, combined_bits.As<uint64_t>() + (pos >> 6u),
                                chunk_bits.As<uint64_t>(),
                                BitmaskWordCount(cur_n) * sizeof(uint64_t), state.device_id),
                "TryEvalChunkedVarcharFilterToBitmask:memcpy_d2d");
        });

    if (input.has_filter_bitmask) {
        out_bits = IntersectBitmasksOnGpu(input.filter_bitmask, combined_bits, input.row_count,
                                          state.device_id);
        state.RecordKernelLaunch(1ULL);
    } else {
        out_bits = std::move(combined_bits);
    }
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
