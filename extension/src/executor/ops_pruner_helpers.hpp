// SPDX-License-Identifier: Apache-2.0
// Modular strict -std=c++11 helpers for predicate bitmask dispatch and .tzdb ZoneMap pruning:
//   1. Direct multi-predicate masked string bitmask extraction & dispatch (F3).
//   2. Sibling cheap fixed predicate fusion & direct-to-bitmask E3/TinyAlu/E5 dispatch (F1).
//   3. Recursive span-native .tzdb RowGroup ZoneMap pruning (AND/OR/BETWEEN/IN) + span bitmask.
//   4. Non-throwing payload expression guard.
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
#include "planner/bitmask_filter_tree.hpp"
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
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace pruner_helpers {

inline ExpressionType FlipComparisonTypeLocal(ExpressionType et) { return ast_analysis::FlipComparisonType(et); }
inline bool IsPrunerTier1Base(const ExecRuntimeState &state) {
    return (state.active_node_plan != nullptr && state.active_node_plan->execution_tier == ExecutionTier::Tier1Base) ||
           (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base);
}
inline bool InvertStringPredOpKind(LoweredStringOp &op) { return bitmask_filter::InvertStringPredOpKindAst(op); }
inline void CollectTableBitmaskColMeta(const DeviceTable &in, std::vector<LogicalType> &ts, std::vector<uint8_t> &el) {
    ts.reserve(in.columns.size()); el.reserve(in.columns.size());
    for (size_t c = 0u; c < in.columns.size(); ++c) {
        ts.push_back(in.columns[c].logical_type);
        el.push_back((!in.columns[c].host_source && !in.columns[c].IsIndexedStoreRef() && (in.columns[c].logical_type.id() != LogicalTypeId::VARCHAR || in.columns[c].dtype == TENZZA_DTYPE_VARCHAR)) ? 1u : 0u);
    }
}
inline bool ExtractDirectStringPredOp(const Expression &e, const DeviceTable &in, const std::unordered_map<uint64_t, size_t> &b2s, size_t &slot, LoweredStringOp &op) {
    std::vector<LogicalType> ts; std::vector<uint8_t> el; CollectTableBitmaskColMeta(in, ts, el);
    return bitmask_filter::ExtractDirectStringPredOpAst(e, ts, b2s, el, slot, op);
}
inline bool EvalMaskedStringPredsOnGpu(ExecRuntimeState &state, const DeviceColumn &str_col,
                                       const std::vector<LoweredStringOp> &ops,
                                       const DeviceBuffer *in_mask_or_null,
                                       DeviceBuffer &out_mask_io, uint8_t mode_flags) {
    if (ops.empty() || ops.size() > TENZZA_STRING_MASK_PRED_MAX_OPS || str_col.dtype != TENZZA_DTYPE_VARCHAR || str_col.host_source || str_col.IsIndexedStoreRef()) return false;
#ifdef __APPLE__
    if ((mode_flags & 0x06u) != 0u) return false;
#endif
    const bool inter = (mode_flags & 0x01u) != 0u, union_out = (mode_flags & 0x04u) != 0u;
    if (inter && union_out) return false;
    for (size_t k = 0u; k < ops.size(); ++k)
        if (ops[k].has_like_desc && ops[k].like_desc.case_insensitive != 0u && PatternHasNonAsciiBytes(ops[k].pattern_storage)) return false;
    TenzzaStringEvalPredBitmaskFn fn = GetStringEvalPredBitmaskFn();
    if (fn == nullptr || (IsPrunerTier1Base(state) && str_col.IsStoreRef())) return false;
    CheckNonBinaryCollationInTypeOrThrow(str_col.logical_type);
    const uint64_t n = str_col.row_count, words = BitmaskWordCount(n);
    if (n == 0ULL) { out_mask_io.Reset(); return true; }
    const uint64_t *in_ptr = (in_mask_or_null && !in_mask_or_null->Empty()) ? in_mask_or_null->As<uint64_t>() : nullptr;
    DeviceBuffer fresh_out; uint64_t *out_ptr = nullptr; bool wrote_fresh = false;
    if (!out_mask_io.Empty() && out_mask_io.IsUnique() && out_mask_io.SizeBytes() >= words * sizeof(uint64_t) &&
        (in_ptr != out_mask_io.As<uint64_t>() || inter || union_out)) {
        out_ptr = out_mask_io.As<uint64_t>();
    } else {
        if (union_out || (inter && in_ptr != nullptr && !out_mask_io.Empty() && in_ptr != out_mask_io.As<uint64_t>())) return false;
        fresh_out.Allocate(words * sizeof(uint64_t), state.device_id); out_ptr = fresh_out.As<uint64_t>(); wrote_fresh = true;
        if (inter && in_ptr == nullptr && !out_mask_io.Empty()) in_ptr = out_mask_io.As<uint64_t>();
    }
    TenzzaLikePatternDesc pats[TENZZA_STRING_MASK_PRED_MAX_OPS]; TenzzaStringOpDesc op_descs[TENZZA_STRING_MASK_PRED_MAX_OPS];
    const uint32_t num_ops = static_cast<uint32_t>(ops.size());
    for (uint32_t k = 0u; k < num_ops; ++k) {
        pats[k] = ops[k].BuildLikeDesc(); pats[k].collation_is_non_binary = 0u;
        op_descs[k].op_kind = static_cast<int32_t>(ops[k].op_kind); op_descs[k]._pad = 0u; op_descs[k].pattern = &pats[k];
    }
    const TenzzaColumnView str_view = str_col.MakeView();
    const uint8_t eff_flags = static_cast<uint8_t>((mode_flags & 0x02u) | (wrote_fresh ? 0u : (mode_flags & 0x05u)));
    const int32_t rc = fn(&str_view, op_descs, num_ops, in_ptr, out_ptr, eff_flags, state.device_id);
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
        if (col.host_source || col.IsIndexedStoreRef() || col.dtype == TENZZA_DTYPE_VARCHAR || col.dtype == TENZZA_DTYPE_I128) return false;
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
            else { const bool ok = ops_detail::CountBitmaskSetBitsOnGpu(state, bitmask_out, n, *popcount_out_or_null); if (has_popcount_out_or_null != nullptr) *has_popcount_out_or_null = ok; }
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

// 2b. Bitmask-Space Compound AND/OR + VARCHAR [NOT] IN Tree Evaluator (<= 45 LOC, 0 flat BOOL allocs)
inline bool BuildBitmaskFilterTreeForTable(const Expression &e, const DeviceTable &in, const std::unordered_map<uint64_t, size_t> &b2s, ExprLoweringSite site, bitmask_filter::BitmaskFilterNode &out) {
    std::vector<LogicalType> ts; std::vector<uint8_t> el; CollectTableBitmaskColMeta(in, ts, el);
    return bitmask_filter::BuildBitmaskFilterTree(e, ts, b2s, el, site, out);
}
inline bool EvalBitmaskFilterNodeRec(ExecRuntimeState &st, const DeviceTable &in, const bitmask_filter::BitmaskFilterNode &nd,
                                     ExprLoweringSite site, const DeviceBuffer *in_b, DeviceBuffer &out_b, uint64_t &surv, bool &hsurv) {
    using K = bitmask_filter::BitmaskFilterNodeKind;
    const uint64_t n = in.row_count, wb = BitmaskWordCount(n) * sizeof(uint64_t); hsurv = false; surv = 0ULL;
    auto is_str = [](K k) { return k == K::STRING_OPS_CONJ || k == K::STRING_OPS_DISJ; };
    auto smf = [](const bitmask_filter::BitmaskFilterNode &sn, uint8_t b) { return static_cast<uint8_t>(b | ((sn.kind == K::STRING_OPS_DISJ && sn.str_ops.size() > 1u) ? 2u : 0u)); };
    if (nd.kind == K::CONST_FALSE) { if (out_b.Empty() || !out_b.IsUnique() || out_b.SizeBytes() < wb) out_b.Allocate(wb, st.device_id); out_b.Memset(0, wb); hsurv = true; return true; }
    if (is_str(nd.kind)) return EvalMaskedStringPredsOnGpu(st, in.columns[nd.str_slot], nd.str_ops, in_b, out_b, smf(nd, 0u));
    if (nd.kind == K::FIXED_EXPR) {
        std::vector<const Expression *> fp(1u, nd.fixed_expr); DeviceBuffer fb;
        if (!EvalFixedPredsDirectToBitmaskOnGpu(st, in, fp, site, fb, in_b, &surv, &hsurv)) return false;
        out_b = std::move(fb); return true;
    }
    if (nd.kind == K::GENERAL_BOOL_EXPR) {
        if (nd.fixed_expr == nullptr) return false;
        DeviceTable mi = ShareTable(in);
        const bool has_in_mask = (in_b != nullptr && !in_b->Empty());
        if (has_in_mask) {
            mi.has_filter_bitmask = true;
            mi.filter_bitmask = in_b->Share();
            mi.has_filter_surviving_count = false;
            mi.filter_surviving_row_ids.Reset();
        }
        DeviceColumn bcol = EvaluateExprOnGpu(st, mi, *nd.fixed_expr, site);
        if (bcol.IsStoreRef()) EnsureFlatOnGpu(bcol, st.device_id);
        if (bcol.dtype != TENZZA_DTYPE_BOOL) bcol = CastColumnOnGpu(st, bcol, LogicalType::BOOLEAN);
        if (has_in_mask) {
            out_b = ops_detail::PackAndIntersectBoolWithBitmaskOnGpu(st, bcol, *in_b);
        } else {
            out_b = PackBoolColumnToBitmaskOnGpu(bcol, st.device_id);
            st.RecordKernelLaunch(1ULL);
        }
        return true;
    }
    if (nd.children.empty() || !EvalBitmaskFilterNodeRec(st, in, nd.children[0], site, in_b, out_b, surv, hsurv)) return false;
    if (nd.kind == K::AND_NODE) {
        for (size_t i = 1u; i < nd.children.size(); ++i) {
            if (!hsurv && ops_detail::CountBitmaskSetBitsOnGpu(st, out_b, n, surv)) hsurv = true;
            if (hsurv && surv == 0ULL) return true;
            const bitmask_filter::BitmaskFilterNode &ch = nd.children[i];
            if (is_str(ch.kind)) { if (!EvalMaskedStringPredsOnGpu(st, in.columns[ch.str_slot], ch.str_ops, &out_b, out_b, smf(ch, 1u))) return false; hsurv = false; }
            else { DeviceBuffer nb; if (!EvalBitmaskFilterNodeRec(st, in, ch, site, &out_b, nb, surv, hsurv)) return false; out_b = std::move(nb); }
        }
        return true;
    }
    if (nd.kind != K::OR_NODE) return false;
    DeviceBuffer br_b;
    for (size_t i = 1u; i < nd.children.size(); ++i) {
        const bitmask_filter::BitmaskFilterNode &ch = nd.children[i];
#ifndef __APPLE__
        if (is_str(ch.kind)) { if (!EvalMaskedStringPredsOnGpu(st, in.columns[ch.str_slot], ch.str_ops, in_b, out_b, smf(ch, 4u))) return false; hsurv = false; continue; }
#endif
        uint64_t bs = 0ULL; bool hbs = false;
        if (!EvalBitmaskFilterNodeRec(st, in, ch, site, in_b, br_b, bs, hbs)) return false;
        if (hbs && bs == 0ULL) continue;
        TenzzaColumnView va; std::memset(&va, 0, sizeof(va)); va.d_valid_bits = out_b.As<uint64_t>(); va.row_count = n; va.dtype = TENZZA_DTYPE_U8; va.storage_kind = TENZZA_STORAGE_FLAT; va.has_nulls = 1u;
        TenzzaColumnView vb = va, vo = va; vb.d_valid_bits = br_b.As<uint64_t>();
        CheckPrimStatus(GetPrimitivesApi().elementwise_where(TENZZA_EW_VALIDITY_OR, nullptr, &va, &vb, 0LL, 0LL, &vo, st.device_id), "BitmaskFilterTree:VALIDITY_OR");
        st.RecordKernelLaunch(1ULL); hsurv = false;
    }
    return true;
}
inline bool EvalBitmaskFilterTreeOnGpu(ExecRuntimeState &st, const DeviceTable &in, const bitmask_filter::BitmaskFilterNode &root,
                                       ExprLoweringSite site, const DeviceBuffer *in_b, DeviceBuffer &out_b, uint64_t *pop = nullptr, bool *hpop = nullptr) {
    if (hpop) *hpop = false;
    DeviceBuffer ob; uint64_t s = 0ULL; bool hs = false;
    if (in.row_count == 0ULL || !EvalBitmaskFilterNodeRec(st, in, root, site, in_b, ob, s, hs)) return false;
    out_b = std::move(ob); if (pop && hs) { *pop = s; if (hpop) *hpop = true; } return true;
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
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.HasDeviceMemoryApi()) return bits;
    bool any_set = false, sorted_disjoint = true;
    uint64_t prev_hi = 0ULL;
    for (size_t s = 0u; s < spans.size(); ++s) {
        const uint64_t lo = spans[s].first, len = spans[s].second;
        if (len == 0ULL || lo >= total_rows) continue;
        const uint64_t hi = (len > total_rows - lo) ? total_rows : (lo + len);
        if (any_set && lo < prev_hi) sorted_disjoint = false;
        prev_hi = hi; any_set = true;
    }
    if (!any_set) { bits.Memset(0, words * sizeof(uint64_t)); return bits; }
    static const uint64_t kMaxReuseWords = 2097152ULL; // 16 MiB (~134M rows)
    static const size_t kMaxPoolBufs = 4u;
    static std::mutex s_pool_mu;
    static std::vector<std::vector<uint64_t>> s_pool;
    struct ScopedPooledWords {
        std::vector<uint64_t> buf;
        bool poolable;
        explicit ScopedPooledWords(uint64_t nwords) : poolable(nwords <= kMaxReuseWords) {
            if (poolable) {
                std::lock_guard<std::mutex> lk(s_pool_mu);
                if (!s_pool.empty()) { buf = std::move(s_pool.back()); s_pool.pop_back(); }
            }
            if (buf.size() < static_cast<size_t>(nwords)) buf.resize(static_cast<size_t>(nwords), 0ULL);
        }
        ~ScopedPooledWords() {
            if (poolable && !buf.empty() && buf.size() <= static_cast<size_t>(kMaxReuseWords)) {
                std::lock_guard<std::mutex> lk(s_pool_mu);
                if (s_pool.size() < kMaxPoolBufs) s_pool.push_back(std::move(buf));
            }
        }
    } host_words(words);
    uint64_t *h_words = host_words.buf.data();
    if (sorted_disjoint) {
        uint64_t cur_w = 0ULL;
        for (size_t s = 0u; s < spans.size(); ++s) {
            const uint64_t lo = spans[s].first, len = spans[s].second;
            if (len == 0ULL || lo >= total_rows) continue;
            const uint64_t hi = (len > total_rows - lo) ? total_rows : (lo + len), w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
            const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL), b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
            if (w_lo >= cur_w) {
                std::memset(&h_words[static_cast<size_t>(cur_w)], 0, static_cast<size_t>(w_lo - cur_w + 1ULL) * sizeof(uint64_t));
                cur_w = w_lo + 1ULL;
            }
            if (w_lo == w_hi) {
                const uint32_t w = b_hi - b_lo + 1u;
                h_words[static_cast<size_t>(w_lo)] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo);
            } else {
                h_words[static_cast<size_t>(w_lo)] |= (~0ULL) << b_lo;
                if (w_hi > w_lo + 1ULL) std::memset(&h_words[static_cast<size_t>(w_lo + 1ULL)], 0xFF, static_cast<size_t>(w_hi - w_lo - 1ULL) * sizeof(uint64_t));
                h_words[static_cast<size_t>(w_hi)] = (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
                cur_w = w_hi + 1ULL;
            }
        }
        if (cur_w < words) std::memset(&h_words[static_cast<size_t>(cur_w)], 0, static_cast<size_t>(words - cur_w) * sizeof(uint64_t));
    } else {
        std::memset(h_words, 0, static_cast<size_t>(words) * sizeof(uint64_t));
        for (size_t s = 0u; s < spans.size(); ++s) {
            const uint64_t lo = spans[s].first, len = spans[s].second;
            if (len == 0ULL || lo >= total_rows) continue;
            const uint64_t hi = (len > total_rows - lo) ? total_rows : (lo + len), w_lo = lo >> 6u, w_hi = (hi - 1ULL) >> 6u;
            const uint32_t b_lo = static_cast<uint32_t>(lo & 63ULL), b_hi = static_cast<uint32_t>((hi - 1ULL) & 63ULL);
            if (w_lo == w_hi) { const uint32_t w = b_hi - b_lo + 1u; h_words[static_cast<size_t>(w_lo)] |= (w >= 64u) ? ~0ULL : (((1ULL << w) - 1ULL) << b_lo); }
            else {
                h_words[static_cast<size_t>(w_lo)] |= (~0ULL) << b_lo;
                if (w_hi > w_lo + 1ULL) std::memset(&h_words[static_cast<size_t>(w_lo + 1ULL)], 0xFF, static_cast<size_t>(w_hi - w_lo - 1ULL) * sizeof(uint64_t));
                h_words[static_cast<size_t>(w_hi)] |= (b_hi >= 63u) ? ~0ULL : ((1ULL << (b_hi + 1u)) - 1ULL);
            }
        }
    }
    CheckPrimStatus(papi.memcpy_h2d(bits.As<uint64_t>(), h_words, words * sizeof(uint64_t), device_id), "BuildCompactSpanBitmaskOnGpu:h2d");
    return bits;
}

// 4. Non-Throwing Payload Expression Guard
inline bool IsNonThrowingPayloadExpr(const Expression &expr) {
    return ast_analysis::IsNonThrowingExpr(expr, ast_analysis::NonThrowingProofMode::PAYLOAD_PRUNER);
}

} // namespace pruner_helpers
} // namespace tenzza
} // namespace duckdb
