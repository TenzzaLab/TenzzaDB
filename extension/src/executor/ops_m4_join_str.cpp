// SPDX-License-Identifier: Apache-2.0
// M4 Tier-1 String (2-Pass Unicode Case, Unified NFA Regex) & Join
// (Sort-Merge Range Join J7, ASOF JOIN J8) GPU Executors (strict -std=c++11).
// SC-08 compliant (uses CanonicalFuncName; zero raw function.name checks).

#include "executor/ops_m4_general.hpp"
#include "executor/ops_m4_internal.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_relational_ext.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/column_type.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace gpu_micro;

namespace {

// RAII owner for raw device buffers allocated by tenzza_string_* C ABI calls.
struct ScopedM4RawView {
    TenzzaColumnView view;
    int32_t device_id;
    bool adopted;
    explicit ScopedM4RawView(int32_t dev) : view(), device_id(dev), adopted(false) {}
    ~ScopedM4RawView() {
        if (adopted) return;
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.device_free) return;
        if (view.d_data) (void)papi.device_free(view.d_data, device_id);
        if (view.d_offs) (void)papi.device_free(view.d_offs, device_id);
        if (view.d_lens) (void)papi.device_free(view.d_lens, device_id);
        if (view.d_valid_bits) (void)papi.device_free(view.d_valid_bits, device_id);
    }
    ScopedM4RawView(const ScopedM4RawView &) = delete;
    ScopedM4RawView &operator=(const ScopedM4RawView &) = delete;
};

DeviceColumn AdoptRawFlatViewOnGpu(ScopedM4RawView &g, const LogicalType &lt, TenzzaDType dt, int32_t dev) {
    DeviceColumn col;
    col.logical_type = lt; col.dtype = dt; col.row_count = g.view.row_count;
    col.byte_count = g.view.byte_count; col.has_nulls = (g.view.has_nulls != 0u);
    col.device_id = dev; col.storage_kind = TENZZA_STORAGE_FLAT;
    if (dt == TENZZA_DTYPE_VARCHAR) {
        if (g.view.d_data) col.data = DeviceBuffer::Adopt(g.view.d_data, std::max<uint64_t>(1ULL, g.view.byte_count), dev);
        if (g.view.d_offs) col.offsets = DeviceBuffer::Adopt(g.view.d_offs, (g.view.row_count + 1ULL) * sizeof(uint32_t), dev);
        if (g.view.d_lens && g.view.row_count > 0ULL) col.lengths = DeviceBuffer::Adopt(g.view.d_lens, g.view.row_count * sizeof(uint32_t), dev);
    } else if (g.view.d_data) {
        col.data = DeviceBuffer::Adopt(g.view.d_data, std::max<uint64_t>(1ULL, g.view.row_count * std::max<uint64_t>(1ULL, DTypeElementBytes(dt))), dev);
    }
    if (g.view.d_valid_bits)
        col.valid_bits = DeviceBuffer::Adopt(g.view.d_valid_bits, std::max<uint64_t>(1ULL, BitmaskWordCount(g.view.row_count)) * sizeof(uint64_t), dev);
    g.adopted = true;
    if (dt == TENZZA_DTYPE_VARCHAR && col.row_count > 0ULL && col.lengths.Empty() && !col.offsets.Empty())
        EnsureVarcharLengthsOnGpu(col, dev);
    return col;
}

bool TryExtractConstVarcharLocal(ClientContext &cli, const Expression &expr, bool &is_null, std::string &val) {
    is_null = false; val.clear(); Value v;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) v = expr.Cast<BoundConstantExpression>().value;
    else if (!expr.IsFoldable() || !ExpressionExecutor::TryEvaluateScalar(cli, expr, v)) return false;
    if (v.IsNull()) { is_null = true; return true; }
    if (v.type().id() != LogicalTypeId::VARCHAR) return false;
    val = StringValue::Get(v); return true;
}

inline bool IsVarcharExpr(const unique_ptr<Expression> &e) { return e && e->return_type.id() == LogicalTypeId::VARCHAR; }

DeviceColumn PrepareAsofKeyCol(ExecRuntimeState &st, const DeviceTable &tbl, const Expression &expr) {
    DeviceColumn k = EvaluateExprOnGpu(st, tbl, expr, ExprLoweringSite::JOIN_RESIDUAL);
    if (k.IsNativeNested()) return EncodeNativeNestedSortKeyOnGpu(k, st.device_id);
    if (k.logical_type.id() == LogicalTypeId::INTERVAL || k.logical_type.id() == LogicalTypeId::TIME_TZ)
        return MakeTemporalComparisonKey(st, k);
    EnsureFlatIfRef(k, st.device_id);
    return k;
}

} // namespace

// ============================================================================
// 1. 2-Pass Variable-Length Unicode UPPER / LOWER
// ============================================================================

bool TryEvalUnicodeCase2PassOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, bool to_upper,
                                  const LogicalType &out_ltype, DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    TenzzaStringUnicodeCase2PassAccessorFn fn = GetStringUnicodeCase2PassFn();
    if (!fn || src_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
        state.RecordVariant("str.unicode_case_2pass", "string_unicode_case"); return true;
    }
    DeviceColumn flat_holder;
    const DeviceColumn *eff = &src_col;
    if (src_col.IsStoreRef() || src_col.IsTransientDict()) { flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id); eff = &flat_holder; }
    const TenzzaColumnView sv = eff->MakeView();

    ScopedM4RawView raw_guard(state.device_id);
    int32_t rc = fn(&sv, to_upper ? 1u : 0u, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_OK) {
        out_col = AdoptRawFlatViewOnGpu(raw_guard, out_ltype, TENZZA_DTYPE_VARCHAR, state.device_id);
        state.RecordVariant("str.unicode_case_2pass", "string_unicode_case"); state.RecordKernelLaunch(1ULL); return true;
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL || rc == TENZZA_STRING_ERR_INVALID_ARG) {
        const uint64_t kMaxCap = 0xF0000000ULL;
        uint64_t cap = (raw_guard.view.byte_count > 0ULL) ? raw_guard.view.byte_count : std::max<uint64_t>(64ULL, eff->byte_count * 2ULL + 64ULL);
        for (int att = 0; att < 4; ++att) {
            if (cap > kMaxCap) throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: tenzza_string_unicode_case_2pass exceeds 32-bit offset limit");
            DeviceColumn dst = AllocateDeviceColumn(out_ltype, TENZZA_DTYPE_VARCHAR, eff->row_count, cap, true, state.device_id);
            TenzzaColumnView dv = dst.MakeMutableView();
            rc = fn(&sv, to_upper ? 1u : 0u, &dv, state.device_id);
            if (rc == TENZZA_STRING_OK) {
                dst.row_count = dv.row_count; dst.byte_count = dv.byte_count; dst.has_nulls = (dv.has_nulls != 0u);
                EnsureVarcharLengthsOnGpu(dst, state.device_id); out_col = std::move(dst);
                state.RecordVariant("str.unicode_case_2pass", "string_unicode_case"); state.RecordKernelLaunch(1ULL); return true;
            }
            if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL && att < 3) {
                uint64_t nxt = std::max<uint64_t>(dv.byte_count, cap * 2ULL);
                if (nxt > kMaxCap) nxt = (dv.byte_count > cap) ? dv.byte_count : kMaxCap;
                if (nxt > cap) { cap = nxt; continue; }
            }
            break;
        }
    }
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    MapStringEngineStatusToDuckDBException(rc, "tenzza_string_unicode_case_2pass");
    return false;
}

// ============================================================================
// 2. Unified GPU NFA Regex (MATCHES / FULL_MATCH / EXTRACT / REPLACE)
// ============================================================================

bool ValidateRegexNfaWithEngine(const std::string &pat, const std::string *rew, const std::string &opts,
                                TenzzaRegexNfaMode mode, int32_t group_idx) {
    TenzzaStringRegexNfaValidateAccessorFn vfn = GetStringRegexNfaValidateFn();
    if (!vfn) return false;
    return vfn(pat.empty() ? "" : pat.data(), static_cast<uint32_t>(pat.size()),
               rew ? (rew->empty() ? "" : rew->data()) : nullptr, rew ? static_cast<uint32_t>(rew->size()) : 0u,
               opts.empty() ? nullptr : opts.data(), static_cast<uint32_t>(opts.size()),
               static_cast<uint8_t>(mode), group_idx) == TENZZA_STRING_OK;
}

bool TryEvalRegexNfaOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                          ExprLoweringSite site, DeviceColumn &out_col) {
    const std::string l = CanonicalFuncName(fn);
    const size_t nc = fn.children.size();
    TenzzaRegexNfaMode mode = TENZZA_REGEX_NFA_MATCHES;
    TenzzaDType out_dt = TENZZA_DTYPE_BOOL;
    const Expression *rew_e = nullptr, *grp_e = nullptr, *opt_e = nullptr;

    if (l == "regexp_matches" || l == "regexp_full_match") {
        if ((nc != 2u && nc != 3u) || !IsVarcharExpr(fn.children[0]) || !IsVarcharExpr(fn.children[1]) ||
            fn.return_type.id() != LogicalTypeId::BOOLEAN || (nc == 3u && !IsVarcharExpr(fn.children[2]))) return false;
        mode = (l == "regexp_full_match") ? TENZZA_REGEX_NFA_FULL_MATCH : TENZZA_REGEX_NFA_MATCHES;
        if (nc == 3u) opt_e = fn.children[2].get();
    } else if (l == "regexp_extract") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || nc < 2u || nc > 4u ||
            !IsVarcharExpr(fn.children[0]) || !IsVarcharExpr(fn.children[1]) ||
            (nc >= 3u && (!fn.children[2] || !fn.children[2]->return_type.IsIntegral())) ||
            (nc == 4u && !IsVarcharExpr(fn.children[3]))) return false;
        mode = TENZZA_REGEX_NFA_EXTRACT; out_dt = TENZZA_DTYPE_VARCHAR;
        if (nc >= 3u) grp_e = fn.children[2].get();
        if (nc == 4u) opt_e = fn.children[3].get();
    } else if (l == "regexp_replace") {
        if (fn.return_type.id() != LogicalTypeId::VARCHAR || (nc != 3u && nc != 4u) ||
            !IsVarcharExpr(fn.children[0]) || !IsVarcharExpr(fn.children[1]) || !IsVarcharExpr(fn.children[2]) ||
            (nc == 4u && !IsVarcharExpr(fn.children[3]))) return false;
        mode = TENZZA_REGEX_NFA_REPLACE; out_dt = TENZZA_DTYPE_VARCHAR;
        rew_e = fn.children[2].get();
        if (nc == 4u) opt_e = fn.children[3].get();
    } else return false;

    const Expression *src_e = fn.children[0].get(), *pat_e = fn.children[1].get();
    CheckNonBinaryCollationInTypeOrThrow(src_e->return_type);
    CheckNonBinaryCollationInTypeOrThrow(pat_e->return_type);
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    if (rew_e) CheckNonBinaryCollationInTypeOrThrow(rew_e->return_type);

    TenzzaStringRegexNfaEvalAccessorFn eval_fn = GetStringRegexNfaEvalFn();
    if (!eval_fn) return false;

    bool p_null = false, r_null = false, g_null = false, o_null = false;
    std::string pat_s, rew_s, opt_s; int64_t gval = 0LL;
    if (!TryExtractConstVarcharLocal(state.exec_ctx.client, *pat_e, p_null, pat_s) ||
        (rew_e && !TryExtractConstVarcharLocal(state.exec_ctx.client, *rew_e, r_null, rew_s)) ||
        (grp_e && !m4_detail::TryExtractConstInt64Local(state.exec_ctx.client, *grp_e, g_null, gval)) ||
        (opt_e && !TryExtractConstVarcharLocal(state.exec_ctx.client, *opt_e, o_null, opt_s))) return false;
    if (p_null || r_null || g_null || o_null) {
        out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
        state.RecordVariant("str.regex_nfa", "string_regex_nfa"); state.RecordKernelLaunch(1ULL); return true;
    }
    if (gval < 0LL || gval > 9LL) return false;
    if (GetStringRegexNfaValidateFn() && !ValidateRegexNfaWithEngine(pat_s, rew_e ? &rew_s : nullptr, opt_s, mode, static_cast<int32_t>(gval))) return false;

    DeviceColumn src = EvaluateExprOnGpu(state, input, *src_e, site);
    if (src.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(fn.return_type, out_dt, 0ULL, 0ULL, true, state.device_id);
        state.RecordVariant("str.regex_nfa", "string_regex_nfa"); return true;
    }
    EnsureFlatIfRef(src, state.device_id);

    TenzzaRegexNfaSpec spec{};
    spec.op_mode = static_cast<uint8_t>(mode); spec.extract_group_idx = static_cast<int32_t>(gval);
    spec.pattern_len = static_cast<uint32_t>(pat_s.size()); spec.h_pattern = pat_s.empty() ? "" : pat_s.data();
    if (rew_e) { spec.h_rewrite_or_null = rew_s.empty() ? "" : rew_s.data(); spec.rewrite_len = static_cast<uint32_t>(rew_s.size()); }
    if (!opt_s.empty()) {
        spec.h_options_or_null = opt_s.data(); spec.options_len = static_cast<uint32_t>(opt_s.size());
        for (size_t i = 0u; i < opt_s.size(); ++i) {
            const char ch = opt_s[i];
            if (ch == 'g') spec.global_replace = 1u;
            else if (ch == 'i') spec.case_insensitive = 1u;
            else if (ch == 'c') spec.case_insensitive = 0u;
            else if (ch == 's') spec.dot_matches_nl = 1u;
            else if (ch == 'm' || ch == 'n' || ch == 'p') spec.dot_matches_nl = 0u;
        }
    }
    const TenzzaColumnView sv = src.MakeView();
    ScopedM4RawView raw_guard(state.device_id);
    const int32_t rc = eval_fn(&sv, &spec, &raw_guard.view, state.device_id);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        if (state.forced_variant == "str.regex_nfa") MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regex_nfa_eval");
        return false;
    }
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL)
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: tenzza_string_regex_nfa_eval exceeds 32-bit offset limit");
    if (rc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(rc, "tenzza_string_regex_nfa_eval");
    out_col = AdoptRawFlatViewOnGpu(raw_guard, fn.return_type, out_dt, state.device_id);
    state.RecordVariant("str.regex_nfa", "string_regex_nfa"); state.RecordKernelLaunch(1ULL);
    return true;
}

// ============================================================================
// 5. Sort-Merge Range Join (J7) & ASOF JOIN (J8)
// ============================================================================

bool TryExecuteRangeSortMergeJoinOnGpu(ExecRuntimeState &state, const DeviceTable &build_src, const DeviceTable &probe_src,
                                       const TenzzaTableDesc &build_desc, const TenzzaTableDesc &probe_desc,
                                       const TenzzaJoinPlanDesc &plan, uint64_t init_cap_pairs,
                                       DeviceBuffer &d_probe_ids, DeviceBuffer &d_build_ids, TenzzaJoinResultDesc &res_out) {
    (void)build_src; (void)probe_src;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinRangeSortMerge()) return false;
    uint64_t cap = std::max<uint64_t>(64ULL, init_cap_pairs);
    for (int att = 0; att < 8; ++att) {
        CheckQueryCancelled(state.exec_ctx.client);
        res_out = TenzzaJoinResultDesc{}; res_out.capacity_pairs = cap;
        d_probe_ids.Allocate(cap * sizeof(int32_t), state.device_id);
        d_build_ids.Allocate(cap * sizeof(int32_t), state.device_id);
        res_out.d_probe_row_ids_out = d_probe_ids.As<int32_t>(); res_out.d_build_row_ids_out = d_build_ids.As<int32_t>();
        const int32_t rc = api.join_range_sort_merge(&build_desc, &probe_desc, &plan, &res_out, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) {
            uint64_t nxt = std::max<uint64_t>(res_out.out_match_count, cap * 2ULL);
            cap = (nxt <= cap) ? (cap + 1024ULL) : nxt; continue;
        }
        if (rc == TENZZA_JOIN_ERR_UNSUPPORTED) {
            if (state.forced_variant == "join.j7_sort_merge_range") ThrowOnJoinStatus(rc);
            return false;
        }
        ThrowOnJoinStatus(rc);
        res_out.executed_variant = static_cast<int32_t>(TENZZA_JOIN_VARIANT_J7_SORT_MERGE_RANGE);
        return true;
    }
    throw InternalException("tenzza_join_range_sort_merge exceeded buffer resize attempts");
}

DeviceTable ExecuteAsofJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    CheckQueryCancelled(state.exec_ctx.client);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasJoinAsof()) throw NotImplementedException("tenzza_join_asof_eval unavailable in libtenzza_engine");

    DeviceTable lhs = ExecuteExecNode(state, *node.children[0]), rhs = ExecuteExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs); EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id); EnsureCompactedOnGpu(rhs, state.device_id);

    TenzzaJoinKind jk = TENZZA_JOIN_INNER; bool flipped = false;
    if (!TryMapDuckDbJoinType(node.join_type, jk, flipped) || flipped) throw NotImplementedException("Unsupported JoinType in GPU ASOF JOIN");
    if (jk != TENZZA_JOIN_INNER && jk != TENZZA_JOIN_LEFT && jk != TENZZA_JOIN_RIGHT &&
        jk != TENZZA_JOIN_FULL && jk != TENZZA_JOIN_SEMI && jk != TENZZA_JOIN_ANTI)
        throw NotImplementedException("ASOF JOIN only supports INNER, LEFT, RIGHT, FULL, SEMI, ANTI");

    std::vector<DeviceColumn> pkeys, bkeys; std::vector<TenzzaJoinKeySpec> equi;
    uint32_t p_asof = 0u, b_asof = 0u; uint8_t asof_op = 0u; bool found_asof = false;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left); CheckNonBinaryCollationOrThrow(*cond.right);
        TenzzaJoinRangeOp rop = TENZZA_JOIN_CMP_EQ; bool is_ndf = false;
        if (!TryMapDuckDbComparisonToJoinRangeOp(cond.comparison, rop, is_ndf))
            throw NotImplementedException("Unsupported ASOF join comparison operator");
        DeviceColumn lk = PrepareAsofKeyCol(state, lhs, *cond.left), rk = PrepareAsofKeyCol(state, rhs, *cond.right);
        if (lk.dtype != rk.dtype) rk = CastColumnOnGpu(state, rk, lk.logical_type);
        const uint32_t pidx = static_cast<uint32_t>(pkeys.size()), bidx = static_cast<uint32_t>(bkeys.size());
        pkeys.push_back(std::move(lk)); bkeys.push_back(std::move(rk));
        if (rop == TENZZA_JOIN_CMP_EQ) {
            if (equi.size() >= 15u) throw NotImplementedException("ASOF JOIN exceeds 15 equality partition keys");
            TenzzaJoinKeySpec ks{}; ks.build_col_idx = bidx; ks.probe_col_idx = pidx;
            ks.is_not_distinct_from = is_ndf ? 1u : 0u; ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
            equi.push_back(ks);
        } else if (rop == TENZZA_JOIN_CMP_LT || rop == TENZZA_JOIN_CMP_LE || rop == TENZZA_JOIN_CMP_GT || rop == TENZZA_JOIN_CMP_GE) {
            if (found_asof) throw NotImplementedException("ASOF JOIN expects exactly 1 inequality condition");
            found_asof = true; p_asof = pidx; b_asof = bidx; asof_op = static_cast<uint8_t>(rop);
        } else throw NotImplementedException("Unsupported inequality operator in ASOF JOIN");
    }
    if (!found_asof) throw NotImplementedException("ASOF JOIN missing inequality condition");

    std::vector<TenzzaColumnView> pviews, bviews; pviews.reserve(pkeys.size()); bviews.reserve(bkeys.size());
    for (size_t i = 0u; i < pkeys.size(); ++i) { pviews.push_back(pkeys[i].MakeView()); bviews.push_back(bkeys[i].MakeView()); }
    TenzzaTableDesc pdesc{}, bdesc{};
    pdesc.num_cols = static_cast<uint32_t>(pviews.size()); pdesc.row_count = lhs.row_count; pdesc.cols = pviews.data();
    bdesc.num_cols = static_cast<uint32_t>(bviews.size()); bdesc.row_count = rhs.row_count; bdesc.cols = bviews.data();
    TenzzaAsofJoinPlanDesc aplan{}; aplan.join_kind = static_cast<int32_t>(jk);
    aplan.num_equi_keys = static_cast<uint32_t>(equi.size()); aplan.equi_keys_or_null = equi.empty() ? nullptr : equi.data();
    aplan.build_asof_col_idx = b_asof; aplan.probe_asof_col_idx = p_asof; aplan.asof_cmp_op = asof_op;

    if (node.join_predicate) {
        if (jk != TENZZA_JOIN_INNER && jk != TENZZA_JOIN_LEFT && jk != TENZZA_JOIN_RIGHT && jk != TENZZA_JOIN_FULL)
            throw NotImplementedException("ASOF JOIN residual predicate only supports INNER, LEFT, RIGHT, FULL");
        return ExecuteAsofJoinWithResidualOnGpu(state, node, lhs, rhs, jk, bdesc, pdesc, aplan);
    }

    const bool probe_only = (jk == TENZZA_JOIN_SEMI || jk == TENZZA_JOIN_ANTI);
    uint64_t cap = std::max<uint64_t>(64ULL, (jk == TENZZA_JOIN_RIGHT || jk == TENZZA_JOIN_FULL) ? (lhs.row_count + rhs.row_count) : lhs.row_count);
    DeviceBuffer d_pid, d_bid; TenzzaJoinResultDesc jres{};
    for (int att = 0; att < 6; ++att) {
        CheckQueryCancelled(state.exec_ctx.client);
        jres = TenzzaJoinResultDesc{}; jres.capacity_pairs = cap;
        d_pid.Allocate(cap * sizeof(int32_t), state.device_id); jres.d_probe_row_ids_out = d_pid.As<int32_t>();
        if (!probe_only) { d_bid.Allocate(cap * sizeof(int32_t), state.device_id); jres.d_build_row_ids_out = d_bid.As<int32_t>(); }
        const int32_t rc = api.join_asof_eval(&bdesc, &pdesc, &aplan, &jres, state.device_id);
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL) { cap = std::max<uint64_t>(jres.out_match_count, cap * 2ULL); continue; }
        ThrowOnJoinStatus(rc); break;
    }
    state.RecordVariant("join.j8_asof", "hash_join_asof"); state.RecordKernelLaunch(1ULL);
    const uint64_t out_rows = jres.out_match_count;
    if (out_rows == 0ULL) return m4_detail::MakeEmptyM4SchemaTable(node.output_types, node.output_bindings, state.device_id);

    DeviceTable out; out.row_count = out_rows; out.device_id = state.device_id; out.bindings = node.output_bindings;
    auto append_gathered = [&](const DeviceTable &src, const vector<idx_t> &pmap, const int32_t *ids, bool allow_null) {
        const size_t n = pmap.empty() ? src.columns.size() : pmap.size();
        for (size_t i = 0u; i < n; ++i)
            out.columns.push_back(GatherColumn(src.columns[pmap.empty() ? static_cast<idx_t>(i) : pmap[i]], ids, out_rows, allow_null, state.device_id));
    };
    append_gathered(lhs, node.left_projection_map, d_pid.As<int32_t>(), jk == TENZZA_JOIN_RIGHT || jk == TENZZA_JOIN_FULL);
    if (!probe_only) append_gathered(rhs, node.right_projection_map, d_bid.As<int32_t>(), jk == TENZZA_JOIN_LEFT || jk == TENZZA_JOIN_FULL);
    return out;
}

} // namespace tenzza
} // namespace duckdb
