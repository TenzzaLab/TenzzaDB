// SPDX-License-Identifier: Apache-2.0
// Direct 2-column VARCHAR comparison dispatch (zero-decompression VARCHAR_NATIVE_REF),
// UTF-8 `_`-wildcard LIKE routing for flat/computed strings, and memory-bounded chunked
// wide-VARCHAR Filter-to-bitmask streaming for DS=1 / tight VRAM headroom.
// Strict -std=c++11.
#pragma once

#include "executor/ops_internal.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "abi/string_expr_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "tenzza_string_api.h"

#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline bool ResolveDirectColIdxForVarcharCmp(const DeviceTable &input, const Expression &expr,
                                             size_t &slot_out) {
    idx_t ci = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0 || !input.FindColumnByBinding(cr.binding, ci)) return false;
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        ci = expr.Cast<BoundReferenceExpression>().index;
    } else {
        return false;
    }
    if (ci >= input.columns.size()) return false;
    const DeviceColumn &col = input.columns[ci];
    if (col.dtype != TENZZA_DTYPE_VARCHAR || col.host_source) return false;
    if (!col.IsFlat() &&
        !(col.IsDirectStoreRef() && col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        return false;
    }
    slot_out = static_cast<size_t>(ci);
    return true;
}

inline bool MatchDirect2ColVarcharCmp(const DeviceTable &input, const Expression &expr,
                                      size_t &lhs_slot, size_t &rhs_slot, uint8_t &vm_op_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COMPARISON ||
        expr.return_type.id() != LogicalTypeId::BOOLEAN) {
        return false;
    }
    const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
    if (!cmp.left || !cmp.right) return false;
    if (cmp.left->return_type.id() != LogicalTypeId::VARCHAR ||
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
    default:
        return false;
    }
    return true;
}

inline void Build2ColVarcharCmpProgram(uint8_t vm_op, TenzzaExprProgramDesc &prog) {
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 2u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_VARCHAR;
    prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_VARCHAR;
    prog.instructions[2].opcode = vm_op;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_BOOL;
}

// Evaluates `colA <cmp> colB` directly via `tenzza_expr_eval_vm` without flat decompression when
// at least one side is a direct `VARCHAR_NATIVE_REF`.
inline bool TryEvalDirect2ColVarcharCmpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                             const Expression &expr, DeviceColumn &out_col) {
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

    TenzzaExprProgramDesc prog;
    Build2ColVarcharCmpProgram(vm_op, prog);
    TenzzaColumnView in_views[2];
    in_views[0] = c0.MakeView();
    in_views[1] = c1.MakeView();

    DeviceColumn dst = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                                            input.row_count, 0ULL, true, state.device_id);
    TenzzaColumnView dv = dst.MakeMutableView();
    const int32_t rc = sapi.expr_eval_vm(&prog, in_views, 2u, nullptr, 0u, &dv, state.device_id);
    if (rc != TENZZA_EXPR_OK) return false;
    dst.row_count = dv.row_count;
    dst.has_nulls = (dv.has_nulls != 0u);
    state.RecordVariant("expr.e3_bytecode_vm", "expr_bytecode_vm");
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

// Direct-to-bitmask 2-column VARCHAR_NATIVE_REF comparison for WHERE filters (`colA <cmp> colB`).
inline bool TryEvalDirect2ColVarcharCmpBitmaskOnGpu(ExecRuntimeState &state,
                                                    const DeviceTable &input,
                                                    const vector<unique_ptr<Expression>> &preds,
                                                    DeviceBuffer &out_bits) {
    if (preds.size() != 1u || !preds[0]) return false;
    if (!state.forced_variant.empty() && state.forced_variant != "expr.e3_bytecode_vm") {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.expr_eval_vm == nullptr) return false;
    size_t lhs_slot = 0u, rhs_slot = 0u;
    uint8_t vm_op = 0u;
    if (!MatchDirect2ColVarcharCmp(input, *preds[0], lhs_slot, rhs_slot, vm_op)) return false;
    const DeviceColumn &c0 = input.columns[lhs_slot];
    const DeviceColumn &c1 = input.columns[rhs_slot];
    if (!c0.IsDirectStoreRef() && !c1.IsDirectStoreRef()) return false;

    TenzzaExprProgramDesc prog;
    Build2ColVarcharCmpProgram(vm_op, prog);
    TenzzaColumnView in_views[2];
    in_views[0] = c0.MakeView();
    in_views[1] = c1.MakeView();

    const uint64_t words = BitmaskWordCount(input.row_count);
    DeviceBuffer bits(std::max<uint64_t>(1ULL, words) * sizeof(uint64_t), state.device_id);
    TenzzaColumnView dv;
    std::memset(&dv, 0, sizeof(dv));
    dv.dtype = TENZZA_DTYPE_BOOL;
    dv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.row_count = input.row_count;
    dv.d_data = nullptr;
    dv.d_valid_bits = bits.As<uint64_t>();
    const int32_t rc = sapi.expr_eval_vm(&prog, in_views, 2u, nullptr, 0u, &dv, state.device_id);
    if (rc != TENZZA_EXPR_OK) return false;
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

// Routes any LIKE / ASCII-ILIKE with `_` wildcard (including computed flat VARCHAR expressions
// like `('a' || chr(cp) || 'b') LIKE 'a_b'`) directly to `tenzza_string_eval_compressed` so exact
// UTF-8 codepoint wildcard matching is used in both Default and DS=1 modes.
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
    const std::string ln = StringUtil::Lower(fn.function.name);
    bool case_ins = false;
    bool neg = false;
    bool has_escape_arg = false;
    if (ln == "~~") {
        case_ins = false; neg = false;
    } else if (ln == "!~~") {
        case_ins = false; neg = true;
    } else if (ln == "~~*") {
        case_ins = true; neg = false;
    } else if (ln == "!~~*") {
        case_ins = true; neg = true;
    } else if (ln == "like_escape") {
        case_ins = false; neg = false; has_escape_arg = true;
    } else if (ln == "not_like_escape") {
        case_ins = false; neg = true; has_escape_arg = true;
    } else if (ln == "ilike_escape") {
        case_ins = true; neg = false; has_escape_arg = true;
    } else if (ln == "not_ilike_escape") {
        case_ins = true; neg = true; has_escape_arg = true;
    } else {
        return false;
    }
    if (outer_not) neg = !neg;
    const size_t min_args = has_escape_arg ? 3u : 2u;
    if (fn.children.size() < min_args || !fn.children[0] || !fn.children[1]) return false;
    if (fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR) return false;
    if (fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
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

    DeviceColumn str_col = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    if (str_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (str_col.IsIndexedStoreRef() || str_col.IsTransientDict() ||
        (state.disable_specializations && str_col.IsStoreRef())) {
        EnsureFlatOnGpu(str_col, state.device_id);
    }

    struct LikeTokLocal {
        uint8_t ch;
        bool is_pct;
        bool is_under;
    };
    std::vector<LikeTokLocal> toks;
    toks.reserve(pat.size());
    for (size_t i = 0u; i < pat.size();) {
        if (esc_ch != '\0' && pat[i] == esc_ch) {
            if (i + 1u >= pat.size()) return false;
            LikeTokLocal t = {static_cast<uint8_t>(pat[i + 1u]), false, false};
            toks.push_back(t);
            i += 2u;
        } else if (pat[i] == '%') {
            LikeTokLocal t = {static_cast<uint8_t>('%'), true, false};
            toks.push_back(t);
            ++i;
        } else if (pat[i] == '_') {
            LikeTokLocal t = {static_cast<uint8_t>('_'), false, true};
            toks.push_back(t);
            ++i;
        } else {
            LikeTokLocal t = {static_cast<uint8_t>(pat[i]), false, false};
            toks.push_back(t);
            ++i;
        }
    }
    TenzzaLikePatternDesc ldesc;
    std::memset(&ldesc, 0, sizeof(ldesc));
    ldesc.negated = neg ? 1u : 0u;
    ldesc.collation_is_non_binary = 0u;
    ldesc.case_insensitive = case_ins ? 1u : 0u;
    ldesc.anchored_start = (!toks.empty() && toks.front().is_pct) ? 0u : 1u;
    ldesc.anchored_end = (!toks.empty() && toks.back().is_pct) ? 0u : 1u;
    std::vector<uint8_t> pat_bytes;
    std::vector<uint8_t> wc_bytes;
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
    const int32_t rc = str_col.IsStoreRef()
        ? sapi.string_eval_compressed(&sv, TENZZA_STR_OP_LIKE_MULTI_PERCENT, &ldesc, nullptr, &dv,
                                      state.device_id)
        : (sapi.string_eval_flat != nullptr
               ? sapi.string_eval_flat(&sv, TENZZA_STR_OP_LIKE_MULTI_PERCENT, &ldesc, nullptr, &dv,
                                       state.device_id)
               : sapi.string_eval_compressed(&sv, TENZZA_STR_OP_LIKE_MULTI_PERCENT, &ldesc, nullptr,
                                             &dv, state.device_id));
    if (rc != TENZZA_STRING_OK) return false;
    dst.row_count = dv.row_count;
    dst.has_nulls = (dv.has_nulls != 0u);
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(dst);
    return true;
}

inline void CollectPredUsedColsLocal(const DeviceTable &input, const Expression &expr,
                                     std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0;
        if (input.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) &&
            ci < used.size()) {
            used[ci] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t ci = expr.Cast<BoundReferenceExpression>().index;
        if (ci < used.size()) used[ci] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) {
        CollectPredUsedColsLocal(input, ch, used);
    });
}

// Streams wide-VARCHAR WHERE filter evaluation in bounded 64-row-aligned chunks directly into
// a compact output bitmask (12.5 MiB for 100M rows), keeping peak scratch < 350 MiB with 0 evictions.
inline bool TryEvalChunkedVarcharFilterToBitmask(ExecRuntimeState &state, const DeviceTable &input,
                                                 const vector<unique_ptr<Expression>> &preds,
                                                 DeviceBuffer &out_bits) {
    if (input.row_count <= 4000000ULL || preds.empty() ||
        input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    std::vector<uint8_t> used(input.columns.size(), 0u);
    bool any_xform = false;
    for (size_t i = 0u; i < preds.size(); ++i) {
        if (!preds[i]) continue;
        if (preds[i]->IsVolatile() || preds[i]->HasSubquery() ||
            ExprContainsErrorFunction(*preds[i])) {
            return false;
        }
        CollectPredUsedColsLocal(input, *preds[i], used);
        if (ExprHasComputedVarcharTransform(*preds[i], !state.disable_specializations,
                                            state.disable_specializations)) {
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
    if (!state.disable_specializations && !any_xform && headroom >= (4ULL << 30)) {
        return false;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.elementwise_where == nullptr) return false;

    uint64_t adaptive_chunk = 2097152ULL; // 2M rows (multiple of 64, strictly < 4M threshold)
    if (headroom < (2ULL << 30)) {
        adaptive_chunk = 524288ULL;
    } else if (headroom < (3584ULL << 20)) {
        adaptive_chunk = 1048576ULL;
    }

    const uint64_t total_words = BitmaskWordCount(input.row_count);
    DeviceBuffer combined_bits(total_words * sizeof(uint64_t), state.device_id);
    uint64_t pos = 0ULL;
    while (pos < input.row_count) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, input.row_count - pos);
        if (pos + want < input.row_count) {
            want = (want & ~63ULL);
            if (want < 65536ULL) want = std::min<uint64_t>(65536ULL, input.row_count - pos);
        }
        while (true) {
            try {
                DeviceBuffer d_arange =
                    MakeArangeI32OnGpu(static_cast<int64_t>(pos), want, state.device_id);
                DeviceTable chunk;
                chunk.row_count = want;
                chunk.device_id = state.device_id;
                chunk.bindings = input.bindings;
                chunk.columns.reserve(input.columns.size());
                for (size_t c = 0u; c < input.columns.size(); ++c) {
                    if (used[c] != 0u) {
                        DeviceColumn col_c = GatherColumn(
                            input.columns[c], d_arange.As<int32_t>(), want, false, state.device_id);
                        if (col_c.IsIndexedStoreRef()) EnsureFlatOnGpu(col_c, state.device_id);
                        chunk.columns.push_back(std::move(col_c));
                    } else {
                        chunk.columns.push_back(AllocateDeviceColumn(
                            input.columns[c].logical_type, input.columns[c].dtype, 0ULL, 0ULL,
                            false, state.device_id));
                    }
                }
                DeviceColumn pred_c;
                if (preds.size() == 1u && preds[0] &&
                    TryEvalUtf8WildcardLikeOnGpu(state, chunk, *preds[0],
                                                 ExprLoweringSite::WHERE_FILTER, pred_c)) {
                    // Handled directly with exact UTF-8 wildcard semantics.
                } else {
                    pred_c = EvaluateConjunctionOnGpu(state, chunk, preds,
                                                      ExprLoweringSite::WHERE_FILTER);
                }
                chunk = DeviceTable();
                if (pred_c.IsStoreRef()) EnsureFlatOnGpu(pred_c, state.device_id);
                DeviceBuffer chunk_bits = PackBoolColumnToBitmaskOnGpu(pred_c, state.device_id);
                pred_c = DeviceColumn();
                const uint64_t cwords = BitmaskWordCount(want);
                CheckPrimStatus(
                    DeviceMemcpyD2D(papi, combined_bits.As<uint64_t>() + (pos >> 6u),
                                    chunk_bits.As<uint64_t>(), cwords * sizeof(uint64_t),
                                    state.device_id),
                    "TryEvalChunkedVarcharFilterToBitmask:memcpy_d2d");
                pos += want;
                break;
            } catch (const FlatVarcharOverflowException &) {
                if (want <= 65536ULL) throw;
                want = std::max<uint64_t>(65536ULL, (want / 2ULL) & ~63ULL);
                adaptive_chunk = want;
            }
        }
    }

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
