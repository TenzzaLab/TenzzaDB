// SPDX-License-Identifier: Apache-2.0
// Chunk assembly changes are licensed under LicenseRef-MITNAR-1.0.
// Morsel/row-chunked Native GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions. Strict -std=c++11.

#include "executor/chunked_varchar_ops.hpp"

#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/aqe_runtime.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/substring_slice.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

const uint64_t kDefaultChunkRows = 4194304ULL;
const uint64_t kMinChunkRows = 65536ULL;
const uint64_t kProactiveChunkThreshold = 4000000ULL;
const uint64_t kGeometricMergeHardBytes = 1024ULL << 20;
const uint64_t kGeometricMergeMinVBytes = 16ULL << 20;
const uint64_t kSlackTrimMinAllocBytes = 16ULL << 20;

thread_local int t_chunked_agg_depth = 0;
thread_local int t_chunked_fixed_depth = 0;

struct ScopedDepthInc { int &r; explicit ScopedDepthInc(int &x) : r(x) { ++r; } ~ScopedDepthInc() { --r; } };
using ops_detail::ScopedStoreRefPinGuard;
using ops_detail::ScopedSuppressDagCseGuard;

inline uint64_t SaturatingMulU64(uint64_t a, uint64_t b) {
    return (a == 0ULL || b == 0ULL) ? 0ULL : ((a > std::numeric_limits<uint64_t>::max() / b) ? std::numeric_limits<uint64_t>::max() : (a * b));
}
inline uint32_t CeilDivClampU32(uint64_t num, uint64_t den) {
    if (den == 0ULL) return std::numeric_limits<uint32_t>::max();
    const uint64_t q = num / den + ((num % den) != 0ULL ? 1ULL : 0ULL);
    return (q > std::numeric_limits<uint32_t>::max()) ? std::numeric_limits<uint32_t>::max() : static_cast<uint32_t>(q);
}
inline void EmitChunkedAqeTrigger(ExecRuntimeState &state, uint32_t stage_id, const char *from_s,
                                  const char *to_s, uint64_t rows, const std::string &detail) {
    if (!state.profiler) return;
    AqeTriggerRecord rec;
    rec.stage_id = stage_id; rec.trigger_kind = "LiveVramHeadroom";
    rec.from_strategy = from_s; rec.to_strategy = to_s;
    rec.estimated_rows = rows; rec.actual_rows = rows;
    rec.reason = std::string(OwnerTag(OwnerComponent::AqeRuntime)) + " " + detail;
    state.profiler->RecordAqeTrigger(rec);
}
bool HashColumnsMultiOnGpu(ExecRuntimeState &state, const std::vector<const DeviceColumn *> &cols, DeviceColumn &hash_out) {
    const auto &sapi = GetStringExprEngineApi(); const size_t nk = cols.size();
    if (!sapi.library_loaded || !sapi.string_concat || !nk || nk > 32u) return false;
    std::vector<DeviceColumn> fh; std::vector<TenzzaColumnView> vs; fh.reserve(nk); vs.reserve(nk);
    char tags[32];
    for (size_t k = 0u; k < nk; ++k) {
        const DeviceColumn *c = cols[k]; const LogicalTypeId lid = c->logical_type.id();
        const uint8_t tag = (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) ? 1u
                          : (lid == LogicalTypeId::UHUGEINT ? 2u : (lid == LogicalTypeId::INTERVAL ? 3u
                          : (lid == LogicalTypeId::DECIMAL ? (DecimalType::GetWidth(c->logical_type) <= 4u ? 5u : (DecimalType::GetWidth(c->logical_type) <= 9u ? 6u : 0u)) : 0u)));
        tags[k] = static_cast<char>(tag);
        if (c->IsStoreRef() || c->IsTransientDict()) { fh.push_back(MaterializeStoreRefToFlatOnGpu(*c, state.device_id)); c = &fh.back(); }
        vs.push_back(c->MakeView());
    }
    fused_stage_op::ScopedRawViewGuard rg(state.device_id);
    if (sapi.string_concat(vs.data(), static_cast<uint32_t>(vs.size()), static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), tags, static_cast<uint32_t>(nk), 0u, &rg.view, state.device_id) != TENZZA_STRING_OK || !rg.view.d_data) return false;
    hash_out = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(rg, LogicalType::UBIGINT, TENZZA_DTYPE_U64, state.device_id);
    return true;
}
bool ComputeGroupKeysHashOnGpu(ExecRuntimeState &state, const DeviceTable &chunk, const ExecNode &agg_node, DeviceColumn &hash_out) {
    const size_t nk = agg_node.groups.size();
    if (!nk || nk > 32u) return false;
    std::vector<DeviceColumn> ek; std::vector<const DeviceColumn *> ptrs; ek.reserve(nk); ptrs.reserve(nk);
    for (size_t k = 0u; k < nk; ++k) {
        if (!agg_node.groups[k]) return false;
        ek.push_back(EvaluateExprOnGpu(state, chunk, *agg_node.groups[k], ExprLoweringSite::GROUP_BY_KEY));
        ptrs.push_back(&ek.back());
    }
    return HashColumnsMultiOnGpu(state, ptrs, hash_out);
}
inline DeviceColumn MakeHashModEqMaskOnGpu(ExecRuntimeState &state, const DeviceColumn &hc, uint64_t np, uint64_t pid) {
    gpu_micro::GpuProg p; const uint8_t r0 = p.In(hc), rm = p.Bin(TENZZA_EOP_MOD, r0, p.U64(np), TENZZA_DTYPE_U64);
    return p.Run(state, p.Bin(TENZZA_EOP_EQUAL, rm, p.U64(pid), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
inline const int32_t *RemapActivePartitionIdsOnGpu(const DeviceTable &base, const DeviceBuffer &owned_act, const int32_t *d_act,
                                                   uint64_t arows, const int32_t *d_local, uint64_t pcnt, DeviceColumn &mapped_out) {
    if (!d_act) return d_local;
    DeviceColumn act; act.logical_type = LogicalType::INTEGER; act.dtype = TENZZA_DTYPE_I32;
    act.row_count = arows; act.device_id = base.device_id;
    act.data = owned_act.Empty() ? base.filter_surviving_row_ids.Share() : owned_act.Share();
    mapped_out = GatherColumn(act, d_local, pcnt, false, base.device_id);
    return mapped_out.data.As<int32_t>();
}
bool ComputeKeyHashMaskModPOnGpu(ExecRuntimeState &state, const DeviceTable &chunk, const ExecNode &agg_node,
                                 uint32_t num_parts, uint32_t part_id, DeviceColumn &mask_out) {
    DeviceColumn hc;
    if (!ComputeGroupKeysHashOnGpu(state, chunk, agg_node, hc)) return false;
    mask_out = MakeHashModEqMaskOnGpu(state, hc, num_parts, part_id);
    return true;
}

bool ExprRefsAnyVarcharCol(const Expression &e) {
    if (ast_analysis::IsBareColOrBoundRef(e)) return e.return_type.id() == LogicalTypeId::VARCHAR;
    bool fd = false; ExpressionIterator::EnumerateChildren(e, [&](const Expression &ch) { if (!fd && ExprRefsAnyVarcharCol(ch)) fd = true; });
    return fd;
}

bool ExprRefsAnyCol(const Expression &e) {
    if (ast_analysis::IsBareColOrBoundRef(e)) return true;
    bool fd = false; ExpressionIterator::EnumerateChildren(e, [&](const Expression &ch) { if (!fd && ExprRefsAnyCol(ch)) fd = true; });
    return fd;
}

bool ExprRefsVarcharStoreRef(const DeviceTable &in, const Expression &e, bool indexed_only) {
    size_t sl = 0u;
    if (fused_stage_op::ResolveBoundColSlot(in, e, sl)) return in.columns[sl].dtype == TENZZA_DTYPE_VARCHAR && (indexed_only ? in.columns[sl].IsIndexedStoreRef() : in.columns[sl].IsStoreRef());
    bool fd = false; ExpressionIterator::EnumerateChildren(e, [&](const Expression &ch) { if (!fd && ExprRefsVarcharStoreRef(in, ch, indexed_only)) fd = true; });
    return fd;
}

bool AnalyzeVarcharTransformShape(const Expression &expr, bool &any_xf, bool &needs_pro,
                                  const DeviceTable *in_opt = nullptr, bool force_t1 = false) {
    if (in_opt && in_opt->row_count > kProactiveChunkThreshold && ExprRefsVarcharStoreRef(*in_opt, expr, true)) { any_xf = needs_pro = true; }
    if (!force_t1 && IsZeroIntermediateFusedVarcharExpr(expr)) { if (expr.return_type.id() == LogicalTypeId::VARCHAR) any_xf = true; return false; }
    if (ast_analysis::IsBareColOrBoundRef(expr)) return expr.return_type.id() == LogicalTypeId::VARCHAR;
    bool child_un = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { if (AnalyzeVarcharTransformShape(ch, any_xf, needs_pro, in_opt, force_t1)) child_un = true; });
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_FUNCTION && ExprRefsAnyCol(expr)) {
        const auto &bf = expr.Cast<BoundFunctionExpression>();
        const std::string ln = CanonicalFuncName(bf);
        if (ln == "string_split" || ln == "str_split" || ln == "string_to_array" ||
            ln == "regexp_extract_all" || ln == "string_split_regex" || ln == "str_split_regex" || ln == "parse_path") {
            any_xf = needs_pro = true; return true;
        }
        size_t vc = 0u;
        for (size_t i = 0u; i < bf.children.size(); ++i) if (bf.children[i] && ExprRefsAnyVarcharCol(*bf.children[i])) ++vc;
        if (vc >= 2u) { any_xf = needs_pro = true; return true; }
    }
    if (expr.return_type.id() != LogicalTypeId::VARCHAR || (cls != ExpressionClass::BOUND_FUNCTION && cls != ExpressionClass::BOUND_CAST && cls != ExpressionClass::BOUND_CASE && cls != ExpressionClass::BOUND_OPERATOR) || !ExprRefsAnyCol(expr)) return false;
    any_xf = true; bool shrink = false, concat = false;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const std::string ln = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        shrink = (ln == "substring" || ln == "left" || ln == "right" || ln == "split_part" || ln == "regexp_extract");
        concat = (ln == "concat" || ln == "concat_ws" || ln == "||");
    }
    const bool refs_v = ExprRefsAnyVarcharCol(expr);
    if (concat || force_t1 || !refs_v) { needs_pro = true; return true; }
    if (shrink) {
        if (in_opt && in_opt->row_count > kProactiveChunkThreshold) {
            const uint64_t hr = QueryLiveArbitratorHeadroomBytes(in_opt->device_id);
            if (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
                (hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB || in_opt->row_count > hr / 48ULL)) {
                needs_pro = true;
            }
        }
        return false;
    }
    if (child_un) { needs_pro = true; return true; }
    return false;
}

DeviceTable SliceChunkTableOnGpu(ExecRuntimeState &state, const DeviceTable &src, const std::vector<uint8_t> &used,
                                 const int32_t *d_ids_opt, uint64_t off, uint64_t &rows_io, uint64_t alignment = 1ULL) {
    const fused_stage_op::FusedStageExecContext sctx(state); uint64_t ad = rows_io; DeviceTable out;
    fused_stage_op::ExecuteChunkedWithAqeOverflowRetry(sctx, rows_io, ad, kMinChunkRows, alignment, "chunked_slice_gather", [&](uint64_t cn) {
        DeviceBuffer ar; const int32_t *di = d_ids_opt ? (d_ids_opt + off) : nullptr;
        if (!di) { ar = MakeArangeI32OnGpu(static_cast<int64_t>(off), cn, state.device_id); di = ar.As<int32_t>(); }
        out = fused_stage_op::GatherCompactTableSubset(src, used, di, cn, true, state.device_id);
    });
    return out;
}

struct SingleOpSliceSpec {
    TenzzaFusedStringChainDesc desc; std::string arg0, arg1; bool const_null;
    SingleOpSliceSpec() : const_null(false) { std::memset(&desc, 0, sizeof(desc)); }
    void Sync() {
        desc.arg0_bytes = arg0.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg0.data()); desc.arg0_len = static_cast<uint32_t>(arg0.size());
        desc.arg1_bytes = arg1.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg1.data()); desc.arg1_len = static_cast<uint32_t>(arg1.size());
    }
};

bool MatchSingleOpDirectSlice(ClientContext *cli, const BoundFunctionExpression &fn, SingleOpSliceSpec &o) {
    o = SingleOpSliceSpec();
    if (fn.return_type.id() != LogicalTypeId::VARCHAR || !ast_analysis::HasBinaryVarcharCollation(fn.return_type) ||
        fn.children.empty() || !fn.children[0] || fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        !ast_analysis::HasBinaryVarcharCollation(fn.children[0]->return_type)) return false;
    const std::string ln = CanonicalFuncName(fn); const size_t nc = fn.children.size();
    if ((ln == "lower" || ln == "upper") && nc == 1u) { o.desc.chain_kind = (ln == "upper") ? TENZZA_STR_CHAIN_SLICE_UPPER : TENZZA_STR_CHAIN_SLICE_LOWER; return true; }
    if ((ln == "trim" || ln == "ltrim" || ln == "rtrim") && (nc == 1u || nc == 2u)) {
        o.desc.trim_side_flags = (ln == "ltrim") ? 1u : ((ln == "rtrim") ? 2u : 3u);
        if (nc == 1u) { o.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_WS; return true; }
        bool cn = false;
        if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR && ast_analysis::HasBinaryVarcharCollation(fn.children[1]->return_type) &&
            fused_stage_op::ExtractConstVarcharOpt(cli, *fn.children[1], cn, o.arg0)) { o.const_null = cn; o.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_CHARS; o.Sync(); return true; }
        return false;
    }
    if (ln == "substring" && (nc == 2u || nc == 3u) && fn.children[1]) {
        bool sn = false, ln_n = false; int64_t sp = 1LL, sl = -1LL;
        if (fused_stage_op::ExtractConstInt64Opt(cli, *fn.children[1], sn, sp) && (nc == 2u || (fn.children[2] && fused_stage_op::ExtractConstInt64Opt(cli, *fn.children[2], ln_n, sl)))) {
            if (!sn && !ln_n && !NormalizeSubstringSlice(fn, sp, sl)) return false;
            o.const_null = sn || ln_n; o.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR; o.desc.slice_mode = 0u; o.desc.start_pos = sp; o.desc.slice_len = sl; return true;
        }
        return false;
    }
    if ((ln == "left" || ln == "right") && nc == 2u && fn.children[1]) {
        bool nn = false; int64_t nv = 0LL;
        if (fused_stage_op::ExtractConstInt64Opt(cli, *fn.children[1], nn, nv)) { o.const_null = nn; o.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR; o.desc.slice_mode = (ln == "left") ? 1u : 2u; o.desc.slice_len = nv; return true; }
        return false;
    }
    if (ln == "replace" && nc == 3u && fn.children[1] && fn.children[2] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR && fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool n1 = false, n2 = false;
        if (fused_stage_op::ExtractConstVarcharOpt(cli, *fn.children[1], n1, o.arg0) && fused_stage_op::ExtractConstVarcharOpt(cli, *fn.children[2], n2, o.arg1)) { o.const_null = n1 || n2; o.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_REPLACE; o.Sync(); return true; }
        return false;
    }
    if (ln == "split_part" && nc == 3u && fn.children[1] && fn.children[2] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool dn = false, in = false; int64_t iv = 0LL;
        if (fused_stage_op::ExtractConstVarcharOpt(cli, *fn.children[1], dn, o.arg0) && fused_stage_op::ExtractConstInt64Opt(cli, *fn.children[2], in, iv) && (dn || in || iv != 0LL)) { o.const_null = dn || in; o.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART; o.desc.start_pos = iv; o.Sync(); return true; }
    }
    return false;
}

bool MatchOrEvalDirectSliceExpr(ExecRuntimeState *st, const DeviceTable &base, const Expression &expr,
                                uint64_t off, uint64_t cnt, DeviceColumn *out_col) {
    ClientContext *cli = st ? &st->exec_ctx.client : nullptr;
    if (GetStringFusedChainFn()) {
        const Expression *se = nullptr, *de = nullptr, *ie = nullptr; size_t cidx = 0u;
        if (IsSplitPartCoalescePattern(expr, &se, &de, &ie) && se && de && ie &&
            fused_stage_op::ResolveDirectStoreRefVarcharCol(base, *se, cidx) && !base.columns[cidx].has_nulls) {
            SingleOpSliceSpec sp; bool dn = false, in = false; int64_t iv = 0LL;
            if (fused_stage_op::ExtractConstVarcharOpt(cli, *de, dn, sp.arg0) && fused_stage_op::ExtractConstInt64Opt(cli, *ie, in, iv) && !dn && !in && iv != 0LL) {
                if (!st) return true;
                sp.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART; sp.desc.start_pos = iv; sp.desc.slice_row_offset = off; sp.desc.slice_row_count = cnt; sp.Sync();
                return RunFusedChainDescOnGpu(*st, base.columns[cidx], sp.desc, expr.return_type, TENZZA_DTYPE_VARCHAR, "str.slice_stream", *out_col);
            }
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = expr.Cast<BoundFunctionExpression>(); size_t cidx = 0u;
    if (!st ? CanEvalFusedStringChainOnStoreRef(base, fn, cidx) : EvalFusedStringChainSliceOnGpu(*st, base, fn, off, cnt, *out_col)) return true;
    SingleOpSliceSpec sp;
    if (GetStringFusedChainFn() && MatchSingleOpDirectSlice(cli, fn, sp) && fused_stage_op::ResolveDirectStoreRefVarcharCol(base, *fn.children[0], cidx)) {
        if (!st) return true;
        if (sp.const_null) { *out_col = MakeAllNullColumnOnGpu(fn.return_type, cnt, st->device_id); return true; }
        sp.desc.slice_row_offset = off; sp.desc.slice_row_count = cnt;
        return RunFusedChainDescOnGpu(*st, base.columns[cidx], sp.desc, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.slice_stream", *out_col);
    }
    if (GetStringRegexpReplaceFn() && CanonicalFuncName(fn) == "regexp_replace" && (fn.children.size() == 3u || fn.children.size() == 4u) &&
        fn.return_type.id() == LogicalTypeId::VARCHAR && ast_analysis::HasBinaryVarcharCollation(fn.return_type)) {
        std::string pat, rew, opts, ferr; bool nr = false, ok = true;
        for (size_t i = 0u; i < fn.children.size() && ok; ++i) {
            if (!fn.children[i] || fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR || !ast_analysis::HasBinaryVarcharCollation(fn.children[i]->return_type)) ok = false;
            else if (i > 0u) { bool is_n = false; if (!fused_stage_op::ExtractConstVarcharOpt(cli, *fn.children[i], is_n, i == 1u ? pat : (i == 2u ? rew : opts))) ok = false; else nr = nr || is_n; }
        }
        if (ok && (nr || ValidateGeneralRegexpReplace(pat, rew, opts, ferr)) && fused_stage_op::ResolveDirectStoreRefVarcharCol(base, *fn.children[0], cidx)) {
            if (!st) return true;
            if (nr) { *out_col = MakeAllNullColumnOnGpu(fn.return_type, cnt, st->device_id); return true; }
            return RunGeneralRegexpReplaceSliceOnGpu(*st, base.columns[cidx], pat, rew, opts, off, cnt, fn.return_type, *out_col);
        }
    }
    return false;
}

struct DirectBottomProjPlan {
    bool enabled, any_non_direct; std::vector<uint8_t> direct_mask, fallback_used_cols;
    DirectBottomProjPlan() : enabled(false), any_non_direct(false) {}
};

DirectBottomProjPlan PrepareDirectBottomProjPlan(ExecRuntimeState &state, const DeviceTable &base, const std::vector<const ExecNode *> &pc, const int32_t *d_ids) {
    DirectBottomProjPlan pl; pl.fallback_used_cols.assign(base.columns.size(), 0u);
    const fused_stage_op::FusedStageExecContext sctx(state);
    if (d_ids || pc.empty() || !pc.back() || !fused_stage_op::ResolveStringExecPolicy(sctx).allow_direct_slice_stream) return pl;
    const ExecNode &bp = *pc.back(); pl.direct_mask.assign(bp.expressions.size(), 0u);
    for (size_t i = 0u; i < bp.expressions.size(); ++i) {
        if (bp.expressions[i] && MatchOrEvalDirectSliceExpr(nullptr, base, *bp.expressions[i], 0ULL, 0ULL, nullptr)) { pl.direct_mask[i] = 1u; pl.enabled = true; }
        else { pl.any_non_direct = true; if (bp.expressions[i]) fused_stage_op::CollectExprColRefs(base, *bp.expressions[i], pl.fallback_used_cols); }
    }
    return pl;
}

DeviceTable EvalProjectedChunkOnGpu(ExecRuntimeState &state, const DeviceTable &base, const std::vector<const ExecNode *> &pc,
                                    const DirectBottomProjPlan &dp, const std::vector<uint8_t> &used, const int32_t *d_ids, uint64_t pos, uint64_t &want_io) {
    ScopedSuppressDagCseGuard no_cse(state);
    DeviceTable chunk; size_t sp = pc.size();
    if (dp.enabled) {
        const ExecNode &bp = *pc.back(); DeviceTable stbl;
        if (dp.any_non_direct) stbl = SliceChunkTableOnGpu(state, base, dp.fallback_used_cols, nullptr, pos, want_io);
        const uint64_t cn = want_io; DeviceTable po; po.row_count = cn; po.device_id = state.device_id; po.bindings = bp.output_bindings; po.columns.reserve(bp.expressions.size());
        bool ok = true;
        for (size_t i = 0u; i < bp.expressions.size() && ok; ++i) {
            const Expression &e = *bp.expressions[i];
            if (i < dp.direct_mask.size() && dp.direct_mask[i]) {
                DeviceColumn col;
                if (MatchOrEvalDirectSliceExpr(&state, base, e, pos, cn, &col)) { po.columns.push_back(std::move(col)); continue; }
                std::vector<uint8_t> ou(base.columns.size(), 0u); fused_stage_op::CollectExprColRefs(base, e, ou);
                uint64_t tn = cn; DeviceTable os = SliceChunkTableOnGpu(state, base, ou, nullptr, pos, tn);
                if (tn != cn) ok = false; else po.columns.push_back(EvaluateExprOnGpu(state, os, e, ExprLoweringSite::PROJECTION));
            } else po.columns.push_back(EvaluateExprOnGpu(state, stbl, e, ExprLoweringSite::PROJECTION));
        }
        if (ok) { chunk = std::move(po); sp = pc.size() - 1u; }
    }
    if (sp == pc.size()) chunk = SliceChunkTableOnGpu(state, base, used, d_ids, pos, want_io);
    for (size_t p = sp; p > 0u; --p) chunk = ExecuteProjectionNodeWithInput(state, *pc[p - 1u], std::move(chunk));
    return chunk;
}

ExecNode BuildChunkTopNNode(const ExecNode &tn, uint64_t keep) {
    ExecNode sub; sub.kind = ExecNodeKind::TOP_N; sub.has_limit = true; sub.limit_val = static_cast<int64_t>(keep);
    sub.output_types = tn.output_types; sub.output_bindings = tn.output_bindings; sub.orders.reserve(tn.orders.size());
    for (size_t i = 0u; i < tn.orders.size(); ++i) { ExecOrderSpec os; os.type = tn.orders[i].type; os.null_order = tn.orders[i].null_order; os.expression = tn.orders[i].expression ? tn.orders[i].expression->Copy() : nullptr; sub.orders.push_back(std::move(os)); }
    return sub;
}

void TableBytesSummary(const DeviceTable &t, uint64_t &vbytes, uint64_t &abytes) {
    vbytes = abytes = 0ULL;
    for (size_t c = 0u; c < t.columns.size(); ++c) {
        const DeviceColumn &col = t.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR && col.IsFlat()) vbytes += col.byte_count;
        abytes += col.data.SizeBytes() + col.offsets.SizeBytes() + col.lengths.SizeBytes() + col.valid_bits.SizeBytes() + col.indexed_row_ids.SizeBytes();
    }
}

void TrimOversizedFlatVarcharSlack(DeviceTable &tbl, int32_t dev) {
    if (!tbl.row_count) return;
    DeviceBuffer ar;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        DeviceColumn &col = tbl.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR && col.IsFlat() && col.data.SizeBytes() >= kSlackTrimMinAllocBytes && col.byte_count < col.data.SizeBytes() / 2ULL) {
            if (ar.Empty()) ar = MakeArangeI32OnGpu(0LL, tbl.row_count, dev);
            col = GatherColumn(col, ar.As<int32_t>(), tbl.row_count, false, dev);
        }
    }
}

bool EvalChunkedFixedExprCore(ExecRuntimeState &state, const DeviceTable &in, const Expression &expr, ExprLoweringSite site, DeviceColumn &out_col) {
    TenzzaDType odt = TENZZA_DTYPE_I64;
    if (expr.return_type.id() == LogicalTypeId::VARCHAR || !TryMapLogicalTypeToBridgeDType(expr.return_type, odt) ||
        in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<uint8_t> used(in.columns.size(), 0u); fused_stage_op::CollectExprColRefs(in, expr, used);
    if (std::find(used.begin(), used.end(), static_cast<uint8_t>(1u)) == used.end()) return false;
    const bool has_fmask = in.has_filter_bitmask && !in.filter_bitmask.Empty();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (has_fmask && (!papi.library_loaded || !papi.select_nonzero || !papi.histogram_scatter)) return false;
    ScopedDepthInc dg(t_chunked_fixed_depth); ScopedStoreRefPinGuard pg(in, used);
    ScopedSuppressDagCseGuard no_cse(state);
    const fused_stage_op::FusedStageExecContext sctx(state);
    const bool direct = !has_fmask && (sctx.EffectiveTier() != ExecutionTier::Tier1Base) && MatchOrEvalDirectSliceExpr(nullptr, in, expr, 0ULL, 0ULL, nullptr);
    std::vector<DeviceTable> outs;
    DeviceColumn assembled;
    const uint64_t width = DTypeElementBytes(odt);
    uint64_t ic = plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(
        QueryLiveArbitratorHeadroomBytes(state.device_id), in.row_count);
    // Fixed-width expressions preserve cardinality. Keep one final output
    // and just the current morsel instead of retaining a second complete
    // copy until concatenation. Re-sample headroom after reserving it.
    const bool assemble = width && ic < in.row_count;
    if (assemble) {
        assembled = AllocateDeviceColumn(expr.return_type, odt, in.row_count, 0ULL, false, state.device_id);
        ic = plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(
            QueryLiveArbitratorHeadroomBytes(state.device_id), in.row_count);
    }
    const uint64_t align = has_fmask || assemble ? 64ULL : 1ULL;
    fused_stage_op::StreamChunkedRowsWithOverflowRetry(sctx, in.row_count, ic, kMinChunkRows, align, "chunked_fixed_expr", [&](uint64_t pos, uint64_t &cn) {
        DeviceColumn cc;
        if (has_fmask) {
            DeviceBuffer d_loc(cn * sizeof(uint32_t), state.device_id); uint64_t act_n = 0ULL;
            CheckPrimStatus(papi.select_nonzero(nullptr, in.filter_bitmask.As<uint64_t>() + (pos >> 6u), cn, d_loc.As<uint32_t>(), &act_n, state.device_id), "chunked_fixed_expr:select_active");
            state.RecordKernelLaunch(1ULL);
            if (act_n == 0ULL) {
                cc = MakeAllNullColumnOnGpu(expr.return_type, cn, state.device_id);
            } else if (act_n == cn) {
                cc = EvaluateExprOnGpu(state, SliceChunkTableOnGpu(state, in, used, nullptr, pos, cn, align), expr, site);
            } else {
                DeviceColumn loc_c = gpu_micro::WrapI32Buf(d_loc.Share(), act_n, state.device_id);
                DeviceColumn glob_c;
                if (pos > 0ULL) {
                    gpu_micro::GpuProg ap; const uint8_t r0 = ap.In(loc_c);
                    glob_c = ap.Run(state, ap.Bin(TENZZA_EOP_ADD, r0, ap.I32(static_cast<int32_t>(pos)), TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
                } else glob_c = ShareColumn(loc_c);
                DeviceTable act_tbl = fused_stage_op::GatherCompactTableSubset(in, used, glob_c.data.As<int32_t>(), act_n, true, state.device_id);
                DeviceColumn act_res = EvaluateExprOnGpu(state, act_tbl, expr, site);
                act_tbl = DeviceTable();
                DeviceColumn w1 = gpu_micro::WrapI32Buf(MakeArangeI32OnGpu(1LL, act_n, state.device_id), act_n, state.device_id);
                DeviceColumn slot_p1 = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cn, 0ULL, false, state.device_id);
                TenzzaColumnView wv = w1.MakeView(), sv = slot_p1.MakeMutableView();
                CheckPrimStatus(papi.histogram_scatter(d_loc.As<uint32_t>(), &wv, act_n, static_cast<uint32_t>(cn), &sv, state.device_id), "chunked_fixed_expr:scatter_slot");
                state.RecordKernelLaunch(1ULL); slot_p1.has_nulls = false;
                gpu_micro::GpuProg sp; const uint8_t rs = sp.In(slot_p1);
                DeviceColumn gidx = sp.Run(state, sp.Bin(TENZZA_EOP_SUBTRACT, rs, sp.I32(1), TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
                cc = GatherColumn(act_res, gidx.data.As<int32_t>(), cn, true, state.device_id);
            }
        } else if (!direct || !MatchOrEvalDirectSliceExpr(&state, in, expr, pos, cn, &cc)) {
            cc = EvaluateExprOnGpu(state, SliceChunkTableOnGpu(state, in, used, nullptr, pos, cn, align), expr, site);
        }
        if (assemble) {
            if (cc.logical_type != expr.return_type) cc = CastColumnOnGpu(state, cc, expr.return_type);
            if (!cc.IsFlat()) EnsureFlatOnGpu(cc, state.device_id);
            if (cc.dtype != odt || cc.row_count != cn || cc.data.SizeBytes() < cn * width ||
                (pos & 63u) || pos > in.row_count || cn > in.row_count - pos ||
                ((cn & 63u) && cn != in.row_count - pos))
                throw InternalException("[OWNER:EXECUTOR_EXEC] Invalid fixed expression chunk");
            CheckPrimStatus(DeviceMemcpyD2D(papi, assembled.data.As<uint8_t>() + pos * width,
                                            cc.data.Data(), cn * width, state.device_id), "chunked_fixed_expr:values");
            if (cc.has_nulls) {
                if (!cc.ValidBitsPtr()) throw InternalException("[OWNER:EXECUTOR_EXEC] Missing chunk validity");
                if (assembled.valid_bits.Empty()) {
                    const uint64_t bytes = BitmaskWordCount(in.row_count) * sizeof(uint64_t);
                    assembled.valid_bits.Allocate(bytes, state.device_id);
                    assembled.valid_bits.Memset(255, bytes);
                    assembled.has_nulls = true;
                }
                CheckPrimStatus(DeviceMemcpyD2D(papi, assembled.valid_bits.As<uint64_t>() + (pos >> 6u),
                                                cc.ValidBitsPtr(), BitmaskWordCount(cn) * sizeof(uint64_t),
                                                state.device_id), "chunked_fixed_expr:validity");
            } else if (assembled.has_nulls && (cn & 63u)) {
                const uint64_t tail = (1ULL << (cn & 63u)) - 1ULL;
                CheckPrimStatus(papi.memcpy_h2d(assembled.valid_bits.As<uint64_t>() + ((pos + cn) >> 6u),
                                                &tail, sizeof(tail), state.device_id), "chunked_fixed_expr:tail");
            }
            return;
        }
        DeviceTable ot; ot.row_count = cc.row_count; ot.device_id = state.device_id; ot.bindings.push_back(ColumnBinding(0, 0)); ot.columns.push_back(std::move(cc)); outs.push_back(std::move(ot));
    });
    if (assemble) {
        out_col = std::move(assembled);
        return true;
    }
    DeviceTable m = ConcatDeviceTablesOnGpu(state, outs, vector<LogicalType>(1, expr.return_type), vector<ColumnBinding>(1, ColumnBinding(0, 0)));
    if (m.columns.size() != 1u) return false;
    out_col = std::move(m.columns[0]); return true;
}

bool IsExactIntAvgInputType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT: case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
        return true;
    default: return false;
    }
}

enum ChunkAggDecompKind { CHUNK_AGG_COUNT_LIKE = 0, CHUNK_AGG_SUM = 1, CHUNK_AGG_MIN = 2, CHUNK_AGG_MAX = 3, CHUNK_AGG_AVG = 4 };
struct ChunkAggSpecInfo { ChunkAggDecompKind kind; LogicalType final_type; size_t pa, pb; ChunkAggSpecInfo() : kind(CHUNK_AGG_COUNT_LIKE), final_type(LogicalType::BIGINT), pa(0u), pb(0u) {} };

bool ClassifySingleDecomposableAgg(const Expression &expr, ChunkAggSpecInfo &io) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
    const auto &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
    const std::string ln = CanonicalFuncName(agg); io = ChunkAggSpecInfo(); io.final_type = agg.return_type;
    if (ln == "count_star" || ln == "count") io.kind = CHUNK_AGG_COUNT_LIKE;
    else if (ln == "sum" || ln == "sum_no_overflow") io.kind = CHUNK_AGG_SUM;
    else if (ln == "min") io.kind = CHUNK_AGG_MIN;
    else if (ln == "max") io.kind = CHUNK_AGG_MAX;
    else if (ln == "avg" && agg.children.size() == 1u && agg.children[0]) io.kind = CHUNK_AGG_AVG;
    else return false;
    return true;
}

bool AnalyzeDecomposableAggs(const ExecNode &an, std::vector<ChunkAggSpecInfo> &out) {
    out.clear(); if (an.has_grouping_sets || an.has_extended_aggs) return false; out.reserve(an.expressions.size());
    for (size_t a = 0u; a < an.expressions.size(); ++a) { ChunkAggSpecInfo info; if (!an.expressions[a] || !ClassifySingleDecomposableAgg(*an.expressions[a], info)) return false; out.push_back(info); }
    return true;
}

void ExtractActiveIdsOnce(ExecRuntimeState &state, const DeviceTable &base, DeviceBuffer &owned, const int32_t *&ptr, uint64_t &arows) {
    const uint32_t *u32 = nullptr;
    if (fused_stage_op::ResolveActiveFilterRowIdsOnGpu(state, base, owned, u32, arows, "ChunkedVarcharOps:select_nonzero")) ptr = reinterpret_cast<const int32_t *>(u32);
    else { ptr = nullptr; arows = base.row_count; }
}

const ExecNode *CollectLinearProjChain(const ExecNode *cur, std::vector<const ExecNode *> &out) {
    while (cur && cur->kind == ExecNodeKind::PROJECTION && out.size() < 4u && cur->children.size() == 1u && cur->children[0]) { out.push_back(cur); cur = cur->children[0].get(); }
    return cur;
}

void CollectChunkUsedCols(const DeviceTable &base, const std::vector<const ExecNode *> &pc, const ExecNode *agg_opt, std::vector<uint8_t> &used) {
    used.assign(base.columns.size(), 0u);
    if (!pc.empty()) { for (size_t i = 0u; i < pc.back()->expressions.size(); ++i) if (pc.back()->expressions[i]) fused_stage_op::CollectExprColRefs(base, *pc.back()->expressions[i], used); }
    else if (agg_opt) {
        for (size_t k = 0u; k < agg_opt->groups.size(); ++k) if (agg_opt->groups[k]) fused_stage_op::CollectExprColRefs(base, *agg_opt->groups[k], used);
        for (size_t a = 0u; a < agg_opt->expressions.size(); ++a) if (agg_opt->expressions[a]) fused_stage_op::CollectExprColRefs(base, *agg_opt->expressions[a], used);
    } else std::fill(used.begin(), used.end(), 1u);
}

bool ExecutePureDecomposableChunkedAgg(ExecRuntimeState &state, const ExecNode &an, const std::vector<const ExecNode *> &pc,
                                       const DeviceTable &base, std::vector<ChunkAggSpecInfo> &infos, DeviceTable &out_table,
                                       uint32_t hparts = 1u, uint32_t hpid = 0u,
                                       const int32_t *override_d_ids = nullptr, uint64_t override_arows = 0ULL) {
    const size_t nk = an.groups.size(), na = an.expressions.size();
    std::vector<uint8_t> used; CollectChunkUsedCols(base, pc, &an, used);
    ExecNode pnode, mnode; pnode.kind = mnode.kind = ExecNodeKind::AGGREGATE;
    for (size_t k = 0u; k < nk; ++k) {
        pnode.groups.push_back(an.groups[k]->Copy()); mnode.groups.push_back(make_uniq<BoundReferenceExpression>(an.output_types[k], k));
        pnode.output_types.push_back(an.output_types[k]); mnode.output_types.push_back(an.output_types[k]);
        pnode.output_bindings.push_back(ColumnBinding(0, k)); mnode.output_bindings.push_back(ColumnBinding(0, k));
    }
    size_t npc = nk; std::vector<uint8_t> mcast_i64;
    auto add_m = [&](const BoundAggregateExpression &o, const char *mn, const LogicalType &it, const LogicalType &rt, size_t col, uint8_t ci64) {
        unique_ptr<Expression> mu = o.Copy(); auto &m = mu->Cast<BoundAggregateExpression>();
        m.function.name = mn; m.return_type = rt; m.filter.reset(); m.children.clear(); m.children.push_back(make_uniq<BoundReferenceExpression>(it, col));
        mnode.expressions.push_back(std::move(mu)); mnode.output_types.push_back(rt); mnode.output_bindings.push_back(ColumnBinding(0, col)); mcast_i64.push_back(ci64);
    };
    for (size_t a = 0u; a < na; ++a) {
        const auto &orig = an.expressions[a]->Cast<BoundAggregateExpression>(); auto &info = infos[a];
        if (info.kind == CHUNK_AGG_AVG) {
            const bool exact_int = orig.children[0] && IsExactIntAvgInputType(orig.children[0]->return_type);
            const bool exact_dec = orig.children[0] && orig.children[0]->return_type.id() == LogicalTypeId::DECIMAL;
            const LogicalType sum_lt = exact_dec ? LogicalType::DECIMAL(38, DecimalType::GetScale(orig.children[0]->return_type)) : (exact_int ? LogicalType::HUGEINT : LogicalType::DOUBLE);
            unique_ptr<Expression> psu = orig.Copy(); auto &ps = psu->Cast<BoundAggregateExpression>(); ps.function.name = "sum"; ps.return_type = sum_lt;
            if (!exact_int && !exact_dec && ps.children[0]->return_type.id() != LogicalTypeId::DOUBLE) ps.children[0] = BoundCastExpression::AddCastToType(state.exec_ctx.client, std::move(ps.children[0]), LogicalType::DOUBLE);
            info.pa = npc++; pnode.expressions.push_back(std::move(psu)); pnode.output_types.push_back(sum_lt); pnode.output_bindings.push_back(ColumnBinding(0, info.pa));
            unique_ptr<Expression> pcu = orig.Copy(); auto &pc_a = pcu->Cast<BoundAggregateExpression>(); pc_a.function.name = "count"; pc_a.return_type = LogicalType::BIGINT;
            info.pb = npc++; pnode.expressions.push_back(std::move(pcu)); pnode.output_types.push_back(LogicalType::BIGINT); pnode.output_bindings.push_back(ColumnBinding(0, info.pb));
            add_m(orig, "sum", sum_lt, sum_lt, info.pa, 0u); add_m(orig, "sum", LogicalType::BIGINT, LogicalType::HUGEINT, info.pb, 1u);
        } else {
            info.pa = npc++; pnode.expressions.push_back(orig.Copy()); pnode.output_types.push_back(orig.return_type); pnode.output_bindings.push_back(ColumnBinding(0, info.pa));
            if (info.kind == CHUNK_AGG_COUNT_LIKE) add_m(orig, "sum", orig.return_type, LogicalType::HUGEINT, info.pa, 1u);
            else add_m(orig, info.kind == CHUNK_AGG_SUM ? "sum" : (info.kind == CHUNK_AGG_MIN ? "min" : "max"), orig.return_type, orig.return_type, info.pa, 0u);
        }
    }
    DeviceBuffer owned_ids; const int32_t *d_ids = nullptr; uint64_t arows = 0ULL;
    if (override_d_ids != nullptr) { d_ids = override_d_ids; arows = override_arows; }
    else ExtractActiveIdsOnce(state, base, owned_ids, d_ids, arows);
    if (!arows) {
        if (nk > 0u) { out_table = gpu_micro::MakeEmptySchemaTable(an.output_types, an.output_bindings, state.device_id); return true; }
        vector<LogicalType> bt; for (size_t c = 0u; c < base.columns.size(); ++c) bt.push_back(base.columns[c].logical_type);
        DeviceTable ei = gpu_micro::MakeEmptySchemaTable(bt, base.bindings, state.device_id);
        for (size_t p = pc.size(); p > 0u; --p) ei = ExecuteProjectionNodeWithInput(state, *pc[p - 1u], std::move(ei));
        out_table = ExecuteAggregateNodeOnTable(state, an, std::move(ei)); return true;
    }

    const DirectBottomProjPlan dp = PrepareDirectBottomProjPlan(state, base, pc, d_ids);
    struct PTier { DeviceTable tbl; uint64_t ab, vb; };
    std::vector<PTier> tiers; uint64_t tvb = 0ULL, tab = 0ULL;
    auto push_tier = [&](DeviceTable &&t) {
        TrimOversizedFlatVarcharSlack(t, state.device_id); uint64_t vb = 0ULL, ab = 0ULL; TableBytesSummary(t, vb, ab);
        tvb += vb; tab += ab; tiers.push_back(PTier{std::move(t), ab, vb});
    };
    auto merge_top2 = [&]() {
        PTier r = std::move(tiers.back()); tiers.pop_back(); PTier l = std::move(tiers.back()); tiers.pop_back();
        tab = (tab >= r.ab + l.ab) ? (tab - r.ab - l.ab) : 0ULL; tvb = (tvb >= r.vb + l.vb) ? (tvb - r.vb - l.vb) : 0ULL;
        std::vector<DeviceTable> pv; pv.push_back(std::move(l.tbl)); pv.push_back(std::move(r.tbl));
        DeviceTable cat = ConcatDeviceTablesOnGpu(state, pv, pnode.output_types, pnode.output_bindings); pv.clear();
        DeviceTable cmp = ExecuteAggregateNodeOnTable(state, mnode, std::move(cat)); cat = DeviceTable();
        for (size_t i = 0u; i < mcast_i64.size(); ++i) if (mcast_i64[i]) cmp.columns[nk + i] = CastColumnOnGpu(state, cmp.columns[nk + i], LogicalType::BIGINT);
        cmp.bindings = pnode.output_bindings; push_tier(std::move(cmp));
    };

    ScopedStoreRefPinGuard pin_g(base, used);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t mhard = (hr < (5ULL << 30)) ? std::min<uint64_t>(kGeometricMergeHardBytes, std::max<uint64_t>(128ULL << 20, hr / 6ULL)) : kGeometricMergeHardBytes;
    const fused_stage_op::FusedStageExecContext sctx(state);
    uint64_t pos = 0ULL, achunk = plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(hr, arows);
    while (pos < arows) {
        CheckQueryCancelled(state.exec_ctx.client); uint64_t want = std::min<uint64_t>(achunk, arows - pos); bool hab = false;
        fused_stage_op::ExecuteChunkedWithAqeOverflowRetry(sctx, want, achunk, kMinChunkRows, 1ULL, "chunked_varchar_agg", [&](uint64_t &cn) {
            DeviceTable ch = EvalProjectedChunkOnGpu(state, base, pc, dp, used, d_ids, pos, cn);
            if (hparts > 1u && ch.row_count > 0ULL) {
                DeviceColumn pm; const auto &papi = GetPrimitivesApi();
                if (!ComputeKeyHashMaskModPOnGpu(state, ch, an, hparts, hpid, pm) || !papi.library_loaded || !papi.select_nonzero) { hab = true; return; }
                DeviceBuffer pids(ch.row_count * sizeof(uint32_t), state.device_id); uint64_t pcnt = 0ULL;
                if (papi.select_nonzero(pm.data.As<uint8_t>(), nullptr, ch.row_count, pids.As<uint32_t>(), &pcnt, state.device_id) != TENZZA_PRIM_OK) { hab = true; return; }
                if (!pcnt) return;
                if (pcnt < ch.row_count) ch = fused_stage_op::GatherTablePreservePruned(ch, pids.As<int32_t>(), pcnt, false, state.device_id);
            }
            DeviceTable pt = ExecuteAggregateNodeOnTable(state, pnode, std::move(ch));
            if (pt.row_count > 0ULL) push_tier(std::move(pt));
        });
        if (hab) return false;
        pos += want; achunk = std::min<uint64_t>(achunk, want);
        if (nk > 0u) {
            while (tiers.size() >= 2u) {
                const auto &pv = tiers[tiers.size() - 2u], &tp = tiers.back();
                const bool bal = (tp.ab >= (pv.ab >> 1u) + (pv.ab & 1ULL)) && (tp.ab >= kGeometricMergeMinVBytes || tp.vb >= kGeometricMergeMinVBytes || tiers.size() >= 4u);
                if (!bal && tab < mhard && tvb < mhard && tiers.size() < 10u) break;
                merge_top2();
            }
        } else if (tiers.size() >= 16u) while (tiers.size() >= 2u) merge_top2();
    }
    if (tiers.empty()) { out_table = gpu_micro::MakeEmptySchemaTable(an.output_types, an.output_bindings, state.device_id); return true; }
    while (tiers.size() >= 2u) merge_top2();
    DeviceTable merged = std::move(tiers[0].tbl); tiers.clear();
    DeviceTable ft; ft.row_count = merged.row_count; ft.device_id = state.device_id; ft.bindings = an.output_bindings; ft.columns.reserve(nk + na);
    for (size_t k = 0u; k < nk; ++k) ft.columns.push_back(std::move(merged.columns[k]));
    for (size_t a = 0u; a < na; ++a) {
        DeviceColumn col = infos[a].kind == CHUNK_AGG_AVG
            ? agg_sink_detail::FinalizeMorselAvg(state, merged.columns[infos[a].pa], merged.columns[infos[a].pb],
                  an.expressions[a]->Cast<BoundAggregateExpression>().children[0]->return_type)
            : std::move(merged.columns[infos[a].pa]);
        if (col.logical_type != infos[a].final_type) col = CastColumnOnGpu(state, col, infos[a].final_type);
        ft.columns.push_back(std::move(col));
    }
    out_table = std::move(ft); return true;
}

bool IsSingleArgCountDistinctAgg(const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
    const auto &agg = expr.Cast<BoundAggregateExpression>();
    if (!agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty()) ||
        agg.children.size() != 1u || !agg.children[0]) return false;
    if (CanonicalFuncName(agg) != "count") return false;
    const LogicalType &ct = agg.children[0]->return_type;
    return !ct.IsNested() && ct.id() != LogicalTypeId::INTERVAL && ct.id() != LogicalTypeId::TIME_TZ;
}

bool DedupSingleColValuesOnGpu(ExecRuntimeState &state, DeviceColumn &&in_col, DeviceColumn &out_col,
                               uint64_t *final_count) {
    if (!in_col.row_count) {
        if (final_count) *final_count = 0ULL;
        else out_col = std::move(in_col);
        return true;
    }
    DeviceTable wt; wt.row_count = in_col.row_count; wt.device_id = state.device_id;
    wt.columns.push_back(std::move(in_col));
    std::vector<TenzzaAggKeySpec> ksp(1u); std::memset(&ksp[0], 0, sizeof(TenzzaAggKeySpec));
    std::vector<TenzzaAggSpec> asp(1u); std::memset(&asp[0], 0, sizeof(TenzzaAggSpec));
    asp[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> at(1u, LogicalType::BIGINT);
    std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64);
    std::vector<uint64_t> av(1u, 0ULL);
    DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
    ops_detail::RunGroupedAggWithRetry(state, wt, ksp, asp, at, ad, av, TENZZA_AGG_VARIANT_AUTO,
                                       false, nullptr, d_rep, ok, oa, rd);
    const uint64_t n = rd.out_num_groups;
    if (!n || n > wt.row_count) return false;
    if (final_count) { *final_count = n; return true; }
    // Input is already compact and non-NULL. There is no ordering contract
    // between partial sets, so all-unique batches can retain the original data.
    if (n == wt.row_count) { out_col = std::move(wt.columns[0]); return true; }
    if (d_rep.SizeBytes() < n * sizeof(uint32_t)) return false;
    oa.clear();
    // Gather sizes the string payload from representative lengths after the
    // hash table has been freed, avoiding simultaneous worst-case allocations.
    out_col = GatherColumn(wt.columns[0], d_rep.As<int32_t>(), n, false, state.device_id);
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool ComputeDistinctPartitionMask(ExecRuntimeState &state, const DeviceColumn &col, uint64_t num_parts,
                                  uint64_t part_id, DeviceColumn &mask) {
    DeviceColumn hc;
    if (num_parts < 2u || part_id >= num_parts || !HashColumnsMultiOnGpu(state, std::vector<const DeviceColumn *>(1u, &col), hc)) return false;
    mask = MakeHashModEqMaskOnGpu(state, hc, num_parts, part_id);
    return true;
}

bool ComputePrePartitionIdsU8ForAgg(ExecRuntimeState &state, const DeviceTable &base,
                                    const std::vector<const ExecNode *> &bprojs, const ExecNode &an,
                                    const int32_t *d_active_ids, uint64_t arows, uint32_t np,
                                    DeviceColumn &part_u8_out);

bool CountDistinctChunkedUngroupedOnGpu(ExecRuntimeState &state, const DeviceTable &base,
                                        const std::vector<const ExecNode *> &pc,
                                        const BoundAggregateExpression &agg, uint64_t &count_out) {
    count_out = 0ULL;
    if (agg.children.size() != 1u || !agg.children[0]) return false;
    CheckNonBinaryCollationOrThrow(*agg.children[0]);
    if (agg.filter) CheckNonBinaryCollationOrThrow(*agg.filter);
    const LogicalType &ct = agg.children[0]->return_type;
    if (ct.id() == LogicalTypeId::SQLNULL) return true;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || !papi.select_nonzero) return false;

    std::vector<uint8_t> used;
    if (!pc.empty()) CollectChunkUsedCols(base, pc, nullptr, used);
    else {
        used.assign(base.columns.size(), 0u);
        fused_stage_op::CollectExprColRefs(base, *agg.children[0], used);
        if (agg.filter) fused_stage_op::CollectExprColRefs(base, *agg.filter, used);
    }
    DeviceBuffer owned_ids; const int32_t *d_ids = nullptr; uint64_t arows = 0ULL;
    ExtractActiveIdsOnce(state, base, owned_ids, d_ids, arows);
    if (!arows) return true;

    ScopedStoreRefPinGuard pin_g(base, used);
    ScopedSuppressDagCseGuard no_cse(state);
    const fused_stage_op::FusedStageExecContext sctx(state);
    auto eval_nonnull_val_chunk = [&](const DirectBottomProjPlan &dp, const int32_t *ids,
                                       uint64_t pos, uint64_t &cn, DeviceColumn &val_out) -> bool {
        DeviceTable ch = EvalProjectedChunkOnGpu(state, base, pc, dp, used, ids, pos, cn);
        if (agg.filter && ch.row_count > 0ULL) {
            DeviceColumn fc = EvaluateExprOnGpu(state, ch, *agg.filter, ExprLoweringSite::AGG_FILTER);
            if (fc.IsStoreRef()) EnsureFlatOnGpu(fc, state.device_id);
            if (fc.dtype != TENZZA_DTYPE_BOOL) fc = CastColumnOnGpu(state, fc, LogicalType::BOOLEAN);
            DeviceBuffer fids(ch.row_count * sizeof(uint32_t), state.device_id); uint64_t fcnt = 0ULL;
            CheckPrimStatus(papi.select_nonzero(fc.data.As<uint8_t>(), fc.has_nulls ? fc.valid_bits.As<uint64_t>() : nullptr,
                                                ch.row_count, fids.As<uint32_t>(), &fcnt, state.device_id), "chunked_count_distinct:filter");
            state.RecordKernelLaunch(1ULL);
            if (!fcnt) { val_out = DeviceColumn(); return true; }
            if (fcnt < ch.row_count) ch = fused_stage_op::GatherTablePreservePruned(ch, fids.As<int32_t>(), fcnt, false, state.device_id);
        }
        if (!ch.row_count) { val_out = DeviceColumn(); return true; }
        DeviceColumn vc = EvaluateExprOnGpu(state, ch, *agg.children[0], ExprLoweringSite::AGG_INPUT);
        ch = DeviceTable();
        if (vc.IsStoreRef() || vc.IsTransientDict()) EnsureFlatOnGpu(vc, state.device_id);
        if (vc.has_nulls && !vc.valid_bits.Empty()) {
            DeviceBuffer nn_ids(vc.row_count * sizeof(uint32_t), state.device_id); uint64_t nn_cnt = 0ULL;
            CheckPrimStatus(papi.select_nonzero(nullptr, vc.valid_bits.As<uint64_t>(), vc.row_count,
                                                nn_ids.As<uint32_t>(), &nn_cnt, state.device_id), "chunked_count_distinct:nonnull");
            state.RecordKernelLaunch(1ULL);
            if (!nn_cnt) { val_out = DeviceColumn(); return true; }
            if (nn_cnt < vc.row_count) vc = GatherColumn(vc, nn_ids.As<int32_t>(), nn_cnt, false, state.device_id);
        }
        val_out = std::move(vc);
        return true;
    };

    auto run_pass = [&](const int32_t *ids, uint64_t rows, uint64_t hparts, uint64_t hpid,
                        uint64_t &out_cnt, uint32_t &split) -> bool {
        out_cnt = 0ULL; split = 1u;
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        const uint64_t max_single_bytes = std::min<uint64_t>(384ULL << 20, std::max<uint64_t>(64ULL << 20, hr / 6ULL));
        const uint64_t merge_cap = max_single_bytes / 2ULL;
        const DirectBottomProjPlan dp = PrepareDirectBottomProjPlan(state, base, pc, ids);
        struct DTier { DeviceTable tbl; uint64_t ab; };
        std::vector<DTier> tiers; uint64_t tab = 0ULL;
        const vector<LogicalType> ot(1u, ct); const vector<ColumnBinding> ob(1u, ColumnBinding(0, 0));
        auto push_col = [&](DeviceColumn &&ucol) {
            if (!ucol.row_count) return;
            DeviceTable t; t.row_count = ucol.row_count; t.device_id = state.device_id; t.bindings = ob; t.columns.push_back(std::move(ucol));
            TrimOversizedFlatVarcharSlack(t, state.device_id);
            uint64_t vb = 0ULL, ab = 0ULL; TableBytesSummary(t, vb, ab);
            tab += ab; tiers.push_back(DTier{std::move(t), ab});
        };
        uint64_t pos = 0ULL, achunk = plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(hr, rows);
        auto merge_top2 = [&]() -> bool {
            DTier r = std::move(tiers.back()); tiers.pop_back();
            DTier l = std::move(tiers.back()); tiers.pop_back();
            tab = (tab >= r.ab + l.ab) ? (tab - r.ab - l.ab) : 0ULL;
            std::vector<DeviceTable> pv; pv.push_back(std::move(l.tbl)); pv.push_back(std::move(r.tbl));
            DeviceTable cat = ConcatDeviceTablesOnGpu(state, pv, ot, ob); pv.clear();
            DeviceColumn merged_c;
            const bool last = pos == rows && tiers.empty();
            if (!DedupSingleColValuesOnGpu(state, std::move(cat.columns[0]), merged_c, last ? &out_cnt : nullptr)) return false;
            if (!last) push_col(std::move(merged_c));
            return true;
        };
        while (pos < rows) {
            CheckQueryCancelled(state.exec_ctx.client);
            uint64_t want = std::min<uint64_t>(achunk, rows - pos);
            bool step_ok = true;
            fused_stage_op::ExecuteChunkedWithAqeOverflowRetry(sctx, want, achunk, kMinChunkRows, 1ULL, "chunked_count_distinct", [&](uint64_t &cn) {
                DeviceColumn vc;
                if (!eval_nonnull_val_chunk(dp, ids, pos, cn, vc)) { step_ok = false; return; }
                if (!vc.row_count) return;
                if (hparts > 1u) {
                    DeviceColumn pm;
                    if (!ComputeDistinctPartitionMask(state, vc, hparts, hpid, pm)) { step_ok = false; return; }
                    DeviceBuffer pids(vc.row_count * sizeof(uint32_t), state.device_id); uint64_t pcnt = 0ULL;
                    CheckPrimStatus(papi.select_nonzero(pm.data.As<uint8_t>(), nullptr, vc.row_count, pids.As<uint32_t>(),
                                                        &pcnt, state.device_id), "chunked_count_distinct:part_sel");
                    state.RecordKernelLaunch(1ULL);
                    if (!pcnt) return;
                    if (pcnt < vc.row_count) vc = GatherColumn(vc, pids.As<int32_t>(), pcnt, false, state.device_id);
                }
                if (vc.dtype == TENZZA_DTYPE_VARCHAR && vc.byte_count > max_single_bytes && cn > kMinChunkRows)
                    throw FlatVarcharOverflowException("DISTINCT input chunk exceeds live byte budget");
                DeviceColumn uc;
                const bool last = pos + cn == rows && tiers.empty();
                if (!DedupSingleColValuesOnGpu(state, std::move(vc), uc, last ? &out_cnt : nullptr)) { step_ok = false; return; }
                if (!last) push_col(std::move(uc));
            });
            if (!step_ok) return false;
            pos += want; achunk = std::min<uint64_t>(achunk, want);
            // Split before concatenation can exceed the flat offset limit. Use measured
            // deduplicated bytes for sizing only. Every retry rechecks the live budget.
            auto request_split = [&]() {
                const double pressure = (double(tab) / double(max_single_bytes)) * (double(rows) / double(pos));
                split = 2u;
                while (split < 128u && split < pressure) split <<= 1u;
            };
            if (tab > 2ULL * max_single_bytes && tiers.size() > 1u) { request_split(); return true; }
            while (tiers.size() >= 2u) {
                const auto &pv = tiers[tiers.size() - 2u], &tp = tiers.back();
                const bool bal = (tp.ab >= (pv.ab >> 1u) + (pv.ab & 1ULL)) && (tp.ab >= kGeometricMergeMinVBytes || tiers.size() >= 4u);
                if (!bal && tab < merge_cap && tiers.size() < 8u) break;
                if (!merge_top2()) return false;
            }
            if (pos < rows && tab >= max_single_bytes) { request_split(); return true; }
        }
        while (tiers.size() >= 2u) { if (!merge_top2()) return false; }
        if (!tiers.empty()) out_cnt = tiers[0].tbl.row_count;
        return true;
    };

    uint64_t single_cnt = 0ULL; uint32_t np = 1u;
    if (!run_pass(d_ids, arows, 1u, 0u, single_cnt, np)) return false;
    if (np == 1u) { count_out = single_cnt; return true; }
    const auto &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || !sapi.string_concat) return false;

    // Hash each active key once. Only row IDs cross partitions, and exact keys
    // still decide equality. FILTER may suppress errors in a computed argument.
    const uint64_t live = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t index_bpr = d_ids ? 9ULL : 6ULL; // U8 + local IDs + max(mask, remapped IDs)
    bool can_index = live != plan::MemoryBoundedPolicy::kHeadroomUnknown && arows <= live / 3ULL / index_bpr &&
                     arows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                     (!agg.filter || ast_analysis::IsBareColOrBoundRef(*agg.children[0])) &&
                     !agg.HasSubquery() && !ExprContainsErrorFunction(agg);
    for (const auto *proj : pc) for (const auto &e : proj->expressions)
        if (!e || e->HasSubquery() || ExprContainsErrorFunction(*e)) can_index = false;
    DeviceColumn partitions;
    if (can_index) {
        ExecNode key; key.kind = ExecNodeKind::AGGREGATE; key.groups.push_back(agg.children[0]->Copy());
        can_index = ComputePrePartitionIdsU8ForAgg(state, base, pc, key, d_ids, arows, np, partitions);
    }
    DeviceBuffer local;
    uint64_t total_cnt = 0ULL;
    for (uint32_t p = 0u; p < np; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        const int32_t *ids = d_ids;
        uint64_t rows = arows;
        DeviceColumn mapped;
        if (can_index) {
            rows = ops_detail::SelectPartitionRowIdsReuseOnGpu(
                state, partitions, p, arows, local, "chunked_count_distinct:active_part");
            if (!rows) continue;
            ids = RemapActivePartitionIdsOnGpu(base, owned_ids, d_ids, arows, local.As<int32_t>(), rows, mapped);
        }
        // Subdivide only overflowing buckets. Residues p + k*m modulo m*split
        // are disjoint and cover exactly p modulo m, even with skew or collisions.
        struct Bucket { uint64_t modulus, residue; };
        std::vector<Bucket> pending(1u, Bucket{np, p});
        while (!pending.empty()) {
            const Bucket bucket = pending.back(); pending.pop_back();
            const bool indexed = can_index && bucket.modulus == np;
            uint64_t pcnt = 0ULL; uint32_t split = 1u;
            if (!run_pass(ids, rows, indexed ? 1ULL : bucket.modulus, bucket.residue, pcnt, split)) return false;
            if (split == 1u) { total_cnt += pcnt; continue; }
            if (bucket.modulus > std::numeric_limits<uint64_t>::max() / split) return false;
            for (uint32_t k = 0u; k < split; ++k)
                pending.push_back(Bucket{bucket.modulus * split, bucket.residue + k * bucket.modulus});
        }
    }
    EmitChunkedAqeTrigger(state, 0u, "ChunkedCountDistinct", "PartitionedCountDistinct", arows,
                          "AqeReason::LiveVramHeadroom (parts=" + std::to_string(np) + ")");
    count_out = total_cnt;
    return true;
}

bool ExecuteUngroupedChunkedWithDistinct(ExecRuntimeState &state, const ExecNode &an,
                                         const std::vector<const ExecNode *> &pc,
                                         const DeviceTable &base, DeviceTable &out_table) {
    if (!an.groups.empty() || an.has_grouping_sets || an.has_extended_aggs || an.expressions.empty()) return false;
    const size_t na = an.expressions.size();
    std::vector<size_t> di, cdi; std::vector<ChunkAggSpecInfo> dinfos;
    for (size_t a = 0u; a < na; ++a) {
        if (!an.expressions[a]) return false;
        ChunkAggSpecInfo info;
        if (ClassifySingleDecomposableAgg(*an.expressions[a], info)) { di.push_back(a); dinfos.push_back(info); }
        else if (IsSingleArgCountDistinctAgg(*an.expressions[a])) cdi.push_back(a);
        else return false;
    }
    if (cdi.empty()) return false;
    DeviceTable rd;
    if (!di.empty()) {
        ExecNode dn; dn.kind = ExecNodeKind::AGGREGATE;
        for (size_t i = 0u; i < di.size(); ++i) {
            dn.expressions.push_back(an.expressions[di[i]]->Copy());
            dn.output_types.push_back(an.output_types[di[i]]);
            dn.output_bindings.push_back(ColumnBinding(0, i));
        }
        if (!ExecutePureDecomposableChunkedAgg(state, dn, pc, base, dinfos, rd)) return false;
    }
    std::vector<uint64_t> dcounts(cdi.size(), 0ULL);
    for (size_t i = 0u; i < cdi.size(); ++i) {
        const auto &agg = an.expressions[cdi[i]]->Cast<BoundAggregateExpression>();
        if (!CountDistinctChunkedUngroupedOnGpu(state, base, pc, agg, dcounts[i])) return false;
    }
    std::vector<int8_t> kind(na, 0); std::vector<size_t> slot(na, 0u);
    for (size_t i = 0u; i < di.size(); ++i) { kind[di[i]] = 1; slot[di[i]] = i; }
    for (size_t i = 0u; i < cdi.size(); ++i) { kind[cdi[i]] = 2; slot[cdi[i]] = i; }
    DeviceTable ft; ft.row_count = 1ULL; ft.device_id = state.device_id; ft.bindings = an.output_bindings; ft.columns.reserve(na);
    for (size_t a = 0u; a < na; ++a) {
        if (kind[a] == 1) ft.columns.push_back(std::move(rd.columns[slot[a]]));
        else ft.columns.push_back(MakeConstantColumnOnGpu(Value::BIGINT(static_cast<int64_t>(dcounts[slot[a]])), an.output_types[a], 1ULL, state.device_id));
    }
    out_table = std::move(ft);
    return true;
}

bool ComputePrePartitionIdsU8ForAgg(ExecRuntimeState &state, const DeviceTable &base,
                                    const std::vector<const ExecNode *> &bprojs, const ExecNode &an,
                                    const int32_t *d_active_ids, uint64_t arows, uint32_t np,
                                    DeviceColumn &part_u8_out) {
    const auto &sapi = GetStringExprEngineApi(); const auto &papi = GetPrimitivesApi();
    const size_t nk = an.groups.size();
    if (!sapi.library_loaded || !sapi.string_concat || !papi.library_loaded || !nk || nk > 32u || np < 2u || np > 255u ||
        arows == 0ULL || arows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<uint8_t> used; CollectChunkUsedCols(base, bprojs, &an, used);
    const DirectBottomProjPlan dp = PrepareDirectBottomProjPlan(state, base, bprojs, d_active_ids);
    const fused_stage_op::FusedStageExecContext sctx(state);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    DeviceColumn out_u8 = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, arows, 0ULL, false, state.device_id);
    out_u8.has_nulls = false;
    uint64_t pos = 0ULL, achunk = std::min<uint64_t>(2097152ULL, plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(hr, arows));
    while (pos < arows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(achunk, arows - pos);
        bool ok = true;
        fused_stage_op::ExecuteChunkedWithAqeOverflowRetry(sctx, want, achunk, kMinChunkRows, 1ULL, "chunked_agg_part_u8", [&](uint64_t &cn) {
            DeviceTable ch = EvalProjectedChunkOnGpu(state, base, bprojs, dp, used, d_active_ids, pos, cn);
            DeviceColumn hc;
            if (!ComputeGroupKeysHashOnGpu(state, ch, an, hc)) { ok = false; return; }
            gpu_micro::GpuProg p; const uint8_t r0 = p.In(hc), rm = p.Bin(TENZZA_EOP_MOD, r0, p.U64(np), TENZZA_DTYPE_U64);
            DeviceColumn pid_c = p.Run(state, p.Cast(rm, TENZZA_DTYPE_U8), TENZZA_DTYPE_U8, LogicalType::UTINYINT);
            CheckPrimStatus(DeviceMemcpyD2D(papi, out_u8.data.As<uint8_t>() + pos, pid_c.data.Data(), cn, state.device_id), "chunked_agg_part_u8:memcpy_d2d");
        });
        if (!ok) return false;
        pos += want; achunk = std::min<uint64_t>(achunk, want);
    }
    part_u8_out = std::move(out_u8);
    return true;
}

DeviceTable ApplyHavingFilterChunked(ExecRuntimeState &state, const ExecNode &hf, DeviceTable tbl) {
    if (!tbl.row_count) return gpu_micro::MakeEmptySchemaTable(hf.output_types, hf.output_bindings, state.device_id);
    if (!hf.expressions.empty()) {
        DeviceColumn pred = EvaluateConjunctionOnGpu(state, tbl, hf.expressions, ExprLoweringSite::WHERE_FILTER);
        if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
        DeviceBuffer d_ids(tbl.row_count * sizeof(uint32_t), state.device_id); uint64_t surv = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                                          tbl.row_count, d_ids.As<uint32_t>(), &surv, state.device_id), "ChunkedPartitionedTopN:having_select");
        state.RecordKernelLaunch(1ULL);
        if (!surv) return gpu_micro::MakeEmptySchemaTable(hf.output_types, hf.output_bindings, state.device_id);
        if (surv < tbl.row_count) tbl = GatherTable(tbl, d_ids.As<int32_t>(), surv, false, state.device_id);
    }
    if (hf.projection_map.empty()) { tbl.bindings = hf.output_bindings; return tbl; }
    DeviceTable mapped; mapped.row_count = tbl.row_count; mapped.device_id = state.device_id; mapped.bindings = hf.output_bindings;
    mapped.columns.reserve(hf.projection_map.size());
    for (size_t i = 0u; i < hf.projection_map.size(); ++i) mapped.columns.push_back(ShareColumn(tbl.columns[hf.projection_map[i]]));
    return mapped;
}

} // namespace

uint64_t QueryLiveArbitratorHeadroomBytes(int32_t dev) {
    const auto &papi = GetPrimitivesApi(); TenzzaMemoryArbitratorStats st{};
    if (!papi.library_loaded || !papi.mem_arbitrator_stats || papi.mem_arbitrator_stats(dev, &st) != TENZZA_OK || !st.effective_budget_bytes) return std::numeric_limits<uint64_t>::max();
    const uint64_t u = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
    return (st.effective_budget_bytes > u) ? (st.effective_budget_bytes - u) : 0ULL;
}

bool ExprHasComputedVarcharTransform(const Expression &expr, bool req_non_shrink, bool force_t1) {
    bool ax = false, np = false; (void)AnalyzeVarcharTransformShape(expr, ax, np, nullptr, force_t1);
    return req_non_shrink ? np : ax;
}

bool EvalChunkedFixedExprOnGpu(ExecRuntimeState &state, const DeviceTable &in, const Expression &expr, ExprLoweringSite site, DeviceColumn &out) {
    if (t_chunked_fixed_depth > 0 || in.row_count <= kProactiveChunkThreshold || expr.return_type.id() == LogicalTypeId::VARCHAR) return false;
    const fused_stage_op::FusedStageExecContext sctx(state);
    const bool is_t1 = (sctx.EffectiveTier() == ExecutionTier::Tier1Base);
    const bool refs_vsr = ExprRefsVarcharStoreRef(in, expr, false);
    if (is_t1 && refs_vsr) return EvalChunkedFixedExprCore(state, in, expr, site, out);
    if (refs_vsr && fused_stage_op::ResolveStringExecPolicy(sctx).allow_transient_dict && EvalDictCaseIn(state, in, expr, site, out)) return true;
    bool ax = false, np = false; (void)AnalyzeVarcharTransformShape(expr, ax, np, &in, is_t1);
    if (!refs_vsr && !ax) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!np && ax && (is_t1 || (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown &&
                                (hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB || in.row_count > hr / 48ULL)) ||
                      plan::MemoryBoundedPolicy::ShouldForceChunkedFixedExprOverVarchar(hr, !is_t1, ax))) {
        np = true;
    }
    return np && EvalChunkedFixedExprCore(state, in, expr, site, out);
}

bool EvalChunkedFixedExprOnGpuFallback(ExecRuntimeState &state, const DeviceTable &in, const Expression &expr, ExprLoweringSite site, DeviceColumn &out) {
    return t_chunked_fixed_depth == 0 && in.row_count > kMinChunkRows && expr.return_type.id() != LogicalTypeId::VARCHAR && EvalChunkedFixedExprCore(state, in, expr, site, out);
}

// Chunk retries, hash buckets and mixed aggregate plans can revisit a row.
// Volatile inputs must first be materialized by the ordinary projection path.
static bool CanReplayAggregateInputs(const ExecNode &agg, const std::vector<const ExecNode *> &projections) {
    for (const auto &group : agg.groups) if (group && group->IsVolatile()) return false;
    for (const auto &expr : agg.expressions) if (expr && expr->IsVolatile()) return false;
    for (const auto *projection : projections) {
        if (!projection) return false;
        for (const auto &expr : projection->expressions) if (expr && expr->IsVolatile()) return false;
    }
    return true;
}

bool IsAggregateEligibleForChunkedVarchar(const ExecNode &an, const std::vector<const ExecNode *> &pc, bool req_ns, bool force_t1) {
    if (!CanReplayAggregateInputs(an, pc)) return false;
    std::vector<ChunkAggSpecInfo> infos;
    const bool all_decomp = AnalyzeDecomposableAggs(an, infos);
    bool ungrouped_cd = false;
    if (!all_decomp && an.groups.empty() && !an.has_grouping_sets && !an.has_extended_aggs && !an.expressions.empty()) {
        ungrouped_cd = true;
        for (size_t a = 0u; a < an.expressions.size(); ++a) {
            ChunkAggSpecInfo tmp;
            if (!an.expressions[a] || (!ClassifySingleDecomposableAgg(*an.expressions[a], tmp) && !IsSingleArgCountDistinctAgg(*an.expressions[a]))) {
                ungrouped_cd = false; break;
            }
        }
    }
    if (!all_decomp && !ungrouped_cd) return false;
    auto ok = [&](const Expression &e) { return ExprHasComputedVarcharTransform(e, req_ns, force_t1); };
    for (size_t p = 0u; p < pc.size(); ++p) if (pc[p]) for (size_t i = 0u; i < pc[p]->expressions.size(); ++i) if (pc[p]->expressions[i] && ok(*pc[p]->expressions[i])) return true;
    for (size_t k = 0u; k < an.groups.size(); ++k) if (an.groups[k] && ok(*an.groups[k])) return true;
    for (size_t a = 0u; a < an.expressions.size(); ++a) {
        if (!an.expressions[a]) continue;
        if (ok(*an.expressions[a])) return true;
        if (ungrouped_cd && force_t1 && IsSingleArgCountDistinctAgg(*an.expressions[a]) && ExprRefsAnyVarcharCol(*an.expressions[a])) return true;
    }
    return false;
}

bool ExecuteChunkedVarcharAggregateOnBase(ExecRuntimeState &state, const ExecNode &an, const std::vector<const ExecNode *> &pc,
                                          const DeviceTable &base, DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0 || !CanReplayAggregateInputs(an, pc)) return false;
    ScopedDepthInc dg(t_chunked_agg_depth);
    std::vector<ChunkAggSpecInfo> infos;
    if (AnalyzeDecomposableAggs(an, infos)) return ExecutePureDecomposableChunkedAgg(state, an, pc, base, infos, out_table);
    if (an.groups.empty() && ExecuteUngroupedChunkedWithDistinct(state, an, pc, base, out_table)) return true;
    if (!pc.empty() || an.has_grouping_sets || an.has_extended_aggs || an.expressions.empty()) return false;
    const size_t nk = an.groups.size(), na = an.expressions.size();
    std::vector<size_t> di, ndi; std::vector<ChunkAggSpecInfo> dinfos;
    for (size_t a = 0u; a < na; ++a) {
        if (!an.expressions[a] || an.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        ChunkAggSpecInfo info;
        if (ClassifySingleDecomposableAgg(*an.expressions[a], info)) { di.push_back(a); dinfos.push_back(info); }
        else {
            const auto &ag = an.expressions[a]->Cast<BoundAggregateExpression>();
            if (ExprRefsAnyVarcharCol(ag) || (ag.filter && ExprRefsAnyVarcharCol(*ag.filter))) return false;
            ndi.push_back(a);
        }
    }
    if (di.empty() || ndi.empty()) return false;
    auto mk_sub = [&](const std::vector<size_t> &idx) {
        ExecNode s; s.kind = ExecNodeKind::AGGREGATE;
        for (size_t k = 0u; k < nk; ++k) { s.groups.push_back(an.groups[k]->Copy()); s.output_types.push_back(an.output_types[k]); s.output_bindings.push_back(ColumnBinding(0, k)); }
        for (size_t i = 0u; i < idx.size(); ++i) { s.expressions.push_back(an.expressions[idx[i]]->Copy()); s.output_types.push_back(an.output_types[nk + idx[i]]); s.output_bindings.push_back(ColumnBinding(0, nk + i)); }
        return s;
    };
    ExecNode ndn = mk_sub(ndi), dn = mk_sub(di); DeviceTable rnd, rd;
    try { rnd = ExecuteAggregateNodeOnTable(state, ndn, ShareTable(base)); } catch (const FlatVarcharOverflowException &) { return false; }
    if (!ExecutePureDecomposableChunkedAgg(state, dn, {}, base, dinfos, rd)) return false;
    if (rnd.row_count != rd.row_count) throw InternalException("[OWNER:EXECUTOR_EXEC] Mixed chunked aggregate group count mismatch");
    if (nk > 0u && rd.row_count > 1ULL) {
        auto sort_k = [&](const ExecNode &sn, DeviceTable t) {
            ExecNode o; o.kind = ExecNodeKind::ORDER_BY; o.output_types = sn.output_types; o.output_bindings = sn.output_bindings;
            for (size_t k = 0u; k < nk; ++k) { ExecOrderSpec os; os.type = OrderType::ASCENDING; os.null_order = OrderByNullType::NULLS_FIRST; os.expression = make_uniq<BoundReferenceExpression>(an.output_types[k], k); o.orders.push_back(std::move(os)); }
            return ExecuteSortOrTopNNodeOnTable(state, o, std::move(t));
        };
        rnd = sort_k(ndn, std::move(rnd)); rd = sort_k(dn, std::move(rd));
    }
    std::vector<uint8_t> is_d(na, 0u); std::vector<size_t> ss(na, 0u);
    for (size_t i = 0u; i < di.size(); ++i) { is_d[di[i]] = 1u; ss[di[i]] = nk + i; }
    for (size_t i = 0u; i < ndi.size(); ++i) ss[ndi[i]] = nk + i;
    DeviceTable c; c.row_count = rd.row_count; c.device_id = state.device_id; c.bindings = an.output_bindings; c.columns.reserve(nk + na);
    for (size_t k = 0u; k < nk; ++k) c.columns.push_back(std::move(rd.columns[k]));
    for (size_t a = 0u; a < na; ++a) c.columns.push_back(std::move((is_d[a] ? rd : rnd).columns[ss[a]]));
    out_table = std::move(c); return true;
}

bool AggExprNeedsFlatVarcharMaterialization(const DeviceTable &in, const Expression &e) {
    auto needs_xf = [&](const Expression &x) -> bool {
        bool ax = false, np = false;
        (void)AnalyzeVarcharTransformShape(x, ax, np, &in, false);
        return np;
    };
    if (e.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return needs_xf(e) || (ExprRefsVarcharStoreRef(in, e, true) && (e.return_type.id() == LogicalTypeId::VARCHAR || ExprHasComputedVarcharTransform(e, false)));
    }
    const auto &ag = e.Cast<BoundAggregateExpression>();
    if (ag.filter && (needs_xf(*ag.filter) || (ExprRefsVarcharStoreRef(in, *ag.filter, true) && ExprHasComputedVarcharTransform(*ag.filter, false)))) return true;
    const std::string fn = CanonicalFuncName(ag); const bool cnt_only = (fn == "count" || fn == "count_star" || fn == "count_distinct");
    for (size_t c = 0u; c < ag.children.size(); ++c) {
        if (!ag.children[c]) continue;
        if (needs_xf(*ag.children[c])) return true;
        if (ExprRefsVarcharStoreRef(in, *ag.children[c], true) && (ExprHasComputedVarcharTransform(*ag.children[c], false) || (!cnt_only && ag.children[c]->return_type.id() == LogicalTypeId::VARCHAR))) return true;
    }
    return false;
}

bool IsInsideChunkedVarcharAgg() { return t_chunked_agg_depth > 0; }

bool IsDirectUnindexedVarcharStoreRef(const DeviceTable &in, const Expression &e) {
    size_t sl = 0u;
    if (!fused_stage_op::ResolveBoundColSlot(in, e, sl)) return false;
    const auto &c = in.columns[sl];
    return (c.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF || c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) && !c.IsIndexedStoreRef();
}
bool IsDirectCompressedUngroupedDistinctFastPath(const ExecNode &an, const DeviceTable &in, bool is_tier1) {
    if (is_tier1 || !an.groups.empty() || in.has_filter_bitmask || an.expressions.empty()) return false;
    bool has_cd = false;
    for (size_t a = 0u; a < an.expressions.size(); ++a) {
        if (!an.expressions[a]) continue;
        if (AggExprNeedsFlatVarcharMaterialization(in, *an.expressions[a])) return false;
        if (an.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE || !an.expressions[a]->Cast<BoundAggregateExpression>().IsDistinct()) continue;
        const auto &ba = an.expressions[a]->Cast<BoundAggregateExpression>();
        if (!IsSingleArgCountDistinctAgg(*an.expressions[a]) || ba.filter || !ba.children[0]) return false;
        if (ba.children[0]->return_type.id() == LogicalTypeId::VARCHAR) { if (!IsDirectUnindexedVarcharStoreRef(in, *ba.children[0])) return false; has_cd = true; }
    }
    return has_cd;
}
bool ShouldProactivelyChunkAggInput(const ExecNode &an, const DeviceTable &in, bool is_tier1) {
    if (t_chunked_agg_depth > 0 || in.row_count <= kProactiveChunkThreshold) return false;
    for (size_t a = 0u; a < an.expressions.size(); ++a) {
        if (!an.expressions[a]) continue;
        if (AggExprNeedsFlatVarcharMaterialization(in, *an.expressions[a])) return true;
        if (an.groups.empty() && IsSingleArgCountDistinctAgg(*an.expressions[a])) {
            const auto &ba = an.expressions[a]->Cast<BoundAggregateExpression>();
            if (ba.children[0] && ExprHasComputedVarcharTransform(*ba.children[0], false)) return true;
            if (!is_tier1 && !in.has_filter_bitmask && !ba.filter && ba.children[0] && IsDirectUnindexedVarcharStoreRef(in, *ba.children[0])) continue;
            const uint64_t hr = QueryLiveArbitratorHeadroomBytes(in.device_id);
            const bool tight = hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB &&
                (in.row_count > 16000000ULL || in.row_count > hr / 256ULL);
            if (ba.children[0] && ExprRefsVarcharStoreRef(in, *ba.children[0], false) && tight) return true;
        }
    }
    for (size_t k = 0u; k < an.groups.size(); ++k) {
        if (!an.groups[k]) continue;
        bool ax = false, np = false;
        (void)AnalyzeVarcharTransformShape(*an.groups[k], ax, np, &in, false);
        if (np || (ax && ExprRefsVarcharStoreRef(in, *an.groups[k], true))) return true;
    }
    return false;
}

bool ExecuteChunkedVarcharTopNOnBase(ExecRuntimeState &state, const ExecNode &tn, const std::vector<const ExecNode *> &pc,
                                        const DeviceTable &base, DeviceTable &out_table) {
    if (tn.kind != ExecNodeKind::TOP_N || !tn.has_limit || tn.limit_val < 0LL) return false;
    const uint64_t off = (tn.has_offset && tn.offset_val > 0LL) ? static_cast<uint64_t>(tn.offset_val) : 0ULL, lim = static_cast<uint64_t>(tn.limit_val);
    if (!lim) { out_table = gpu_micro::MakeEmptySchemaTable(tn.output_types, tn.output_bindings, state.device_id); return true; }
    const uint64_t kpc = (lim <= std::numeric_limits<uint64_t>::max() - off) ? (lim + off) : lim; if (kpc > 65536ULL) return false;
    std::vector<uint8_t> used; CollectChunkUsedCols(base, pc, nullptr, used);
    ExecNode ctn = BuildChunkTopNNode(tn, kpc); DeviceBuffer oids; const int32_t *d_ids = nullptr; uint64_t arows = 0ULL;
    ExtractActiveIdsOnce(state, base, oids, d_ids, arows);
    if (!arows) { out_table = gpu_micro::MakeEmptySchemaTable(tn.output_types, tn.output_bindings, state.device_id); return true; }
    const DirectBottomProjPlan dp = PrepareDirectBottomProjPlan(state, base, pc, d_ids);
    const fused_stage_op::FusedStageExecContext sctx(state); std::vector<DeviceTable> parts;
    fused_stage_op::StreamChunkedRowsWithOverflowRetry(sctx, arows, kDefaultChunkRows, kMinChunkRows, 1ULL, "chunked_varchar_topn", [&](uint64_t pos, uint64_t &cn) {
        DeviceTable pt = ExecuteSortOrTopNNodeOnTable(state, ctn, EvalProjectedChunkOnGpu(state, base, pc, dp, used, d_ids, pos, cn));
        if (pt.row_count > 0ULL) parts.push_back(std::move(pt));
    });
    if (parts.empty()) { out_table = gpu_micro::MakeEmptySchemaTable(tn.output_types, tn.output_bindings, state.device_id); return true; }
    out_table = ExecuteSortOrTopNNodeOnTable(state, tn, ConcatDeviceTablesOnGpu(state, parts, tn.output_types, tn.output_bindings));
    return true;
}

DeviceColumn EvalFusedScaleDecimalF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src, uint8_t scale) {
    if (!scale || !src.row_count) return ShareColumn(src);
    gpu_micro::GpuProg p; const uint8_t r0 = p.In(src);
    return p.Run(state, p.Bin(TENZZA_EOP_DIVIDE, r0, p.F64(std::pow(10.0, static_cast<double>(scale))), TENZZA_DTYPE_F64), TENZZA_DTYPE_F64, LogicalType::DOUBLE);
}

DeviceColumn EvalFusedDateTruncDayToTsOnGpu(ExecRuntimeState &state, const DeviceColumn &ch, const LogicalType &ot) {
    uint64_t cm = 0u; if (!PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, cm)) return CastColumnOnGpu(state, ch, ot);
    gpu_micro::GpuProg p; const uint8_t r0 = p.In(ch);
    const uint8_t r1 = p.Emit(TENZZA_EOP_DATE_TRUNC_DAY, 0xFFu, r0, 0u, 0u, TENZZA_DTYPE_I32, 0LL, 0u, static_cast<uint8_t>(ch.dtype));
    return p.Run(state, p.Cast(r1, TENZZA_DTYPE_I64, static_cast<uint8_t>(expr_cast::kLogicalCast | TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW), cm), TENZZA_DTYPE_I64, ot);
}

DeviceColumn EvalFusedDateIntervalOnGpu(ExecRuntimeState &state, const DeviceColumn &tc, const interval_t &iv, bool is_add, const LogicalType &ot) {
    const TenzzaDType odt = (ot.id() == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const uint8_t dt = static_cast<uint8_t>(odt), ovf = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    const int64_t em = is_add ? static_cast<int64_t>(iv.months) : -static_cast<int64_t>(iv.months);
    gpu_micro::GpuProg p; uint8_t cur = p.In(tc);
    if (em) cur = p.Emit(TENZZA_EOP_ADD_MONTHS_INTERVAL, 1u, cur, 0xFFu, 0u, dt, em, ovf);
    else if (tc.dtype != odt) {
        uint64_t cm = 0u;
        if (PlanGpuCast(tc.logical_type, ot, cm)) cur = p.Cast(cur, dt, static_cast<uint8_t>(ovf | (cm ? expr_cast::kLogicalCast : 0u)), cm, 1u);
    }
    const bool hdu = (odt == TENZZA_DTYPE_I32) ? (iv.days != 0) : (iv.days != 0 || iv.micros != 0LL);
    if (hdu) {
        bool hov = false; int64_t dv = 0LL;
        if (odt == TENZZA_DTYPE_I32) dv = static_cast<int64_t>(iv.days);
        else {
            const int64_t ivd = static_cast<int64_t>(iv.days);
            if (ivd > std::numeric_limits<int64_t>::max() / Interval::MICROS_PER_DAY || ivd < std::numeric_limits<int64_t>::min() / Interval::MICROS_PER_DAY) hov = true;
            else {
                const int64_t dus = ivd * Interval::MICROS_PER_DAY;
                if ((iv.micros > 0LL && dus > std::numeric_limits<int64_t>::max() - iv.micros) || (iv.micros < 0LL && dus < std::numeric_limits<int64_t>::min() - iv.micros)) hov = true;
                else dv = dus + iv.micros;
            }
        }
        if (hov || dv) {
            const int64_t pinf = (odt == TENZZA_DTYPE_I32) ? static_cast<int64_t>(std::numeric_limits<int32_t>::max()) : std::numeric_limits<int64_t>::max();
            p.Const(dt, pinf, 0u, 2u); p.Const(dt, -pinf, 0u, 3u); p.Const(dt, 0LL, 0u, 4u);
            p.Bin(TENZZA_EOP_EQUAL, cur, 2u, TENZZA_DTYPE_BOOL, 0u, 0u, 5u); p.Bin(TENZZA_EOP_LESS_THAN_OR_EQUAL, cur, 3u, TENZZA_DTYPE_BOOL, 0u, 0u, 6u);
            p.Bin(TENZZA_EOP_OR, 5u, 6u, TENZZA_DTYPE_BOOL, 0u, 0u, 7u); p.Un(TENZZA_EOP_NOT, 7u, TENZZA_DTYPE_BOOL, 0LL, 0u, 8u); p.Const(dt, 1LL, 0u, 9u);
            if (hov) {
                p.Sel(8u, 2u, 4u, dt, 10u); p.Sel(8u, 9u, 4u, dt, 11u);
                p.Bin(TENZZA_EOP_ADD, 10u, 11u, dt, ovf, 0u, 13u); cur = p.Sel(8u, 13u, cur, dt, 14u);
            } else {
                p.Const(dt, dv, 0u, 10u); p.Sel(8u, cur, 4u, dt, 11u); p.Sel(8u, 10u, 4u, dt, 12u);
                p.Bin(static_cast<uint8_t>(is_add ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT), 11u, 12u, dt, ovf, 0u, 13u);
                p.Bin(TENZZA_EOP_EQUAL, 13u, 2u, TENZZA_DTYPE_BOOL, 0u, 0u, 5u); p.Bin(TENZZA_EOP_LESS_THAN_OR_EQUAL, 13u, 3u, TENZZA_DTYPE_BOOL, 0u, 0u, 6u);
                p.Const(dt, -2LL, 0u, 10u); p.Sel(6u, 10u, 4u, dt, 11u); p.Sel(5u, 9u, 11u, dt, 12u);
                p.Bin(TENZZA_EOP_ADD, 13u, 12u, dt, ovf, 0u, 10u); cur = p.Sel(8u, 10u, cur, dt, 14u);
            }
        }
    }
    if (p.d.num_instructions == 1u) { DeviceColumn o = ShareColumn(tc); o.logical_type = ot; return o; }
    return p.Run(state, cur, dt, ot);
}

DeviceColumn EvalFusedSelectedBranchIndexOnGpu(ExecRuntimeState &state, const DeviceColumn &mask, const DeviceColumn &rank) {
    gpu_micro::GpuProg p; const uint8_t rm = p.In(mask), rr = p.In(rank);
    return p.Run(state, p.Sel(rm, rr, p.I32(-1), TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
}

bool ExecutePartitionedChunkedTopNOverAgg(ExecRuntimeState &state, const ExecNode &tn, DeviceTable &out_table) {
    const bool is_topn = (tn.kind == ExecNodeKind::TOP_N), is_limit = (tn.kind == ExecNodeKind::LIMIT);
    if (t_chunked_agg_depth > 0 || (!is_topn && !is_limit) || !tn.has_limit || tn.limit_val < 0LL ||
        (tn.has_offset && tn.offset_val < 0LL) || (is_topn && tn.orders.empty()) ||
        tn.children.size() != 1u || !tn.children[0]) return false;
    const bool t1 = (fused_stage_op::FusedStageExecContext(state).EffectiveTier() == ExecutionTier::Tier1Base), t2_ok = !t1;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(hr, t2_ok)) return false;

    std::vector<const ExecNode *> uprojs, lprojs, bprojs;
    const ExecNode *cur = CollectLinearProjChain(tn.children[0].get(), uprojs);
    const ExecNode *having_filter = nullptr;
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0]) {
        for (size_t fi = 0u; fi < cur->expressions.size(); ++fi) {
            if (!cur->expressions[fi]) continue;
            if (cur->expressions[fi]->IsVolatile() || cur->expressions[fi]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[fi])) return false;
            CheckNonBinaryCollationOrThrow(*cur->expressions[fi]);
        }
        having_filter = cur;
        cur = CollectLinearProjChain(cur->children[0].get(), lprojs);
    }
    if (!cur || cur->kind != ExecNodeKind::AGGREGATE || cur->groups.empty() || cur->groups.size() > 32u || cur->children.size() != 1u || !cur->children[0]) return false;
    const ExecNode &an = *cur; std::vector<ChunkAggSpecInfo> infos; if (!AnalyzeDecomposableAggs(an, infos)) return false;
    const ExecNode *bch = CollectLinearProjChain(an.children[0].get(), bprojs); if (!bch) return false;
    if (!CanReplayAggregateInputs(an, bprojs)) return false;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const auto &sapi = GetStringExprEngineApi();
    if (!papi.library_loaded || !papi.select_nonzero || !sapi.library_loaded || !sapi.string_concat) return false;
    bool hvgk = false; uint64_t key_bpr = 0ULL;
    for (size_t k = 0u; k < an.groups.size(); ++k) {
        if (!an.groups[k]) return false;
        const LogicalType &gt = an.groups[k]->return_type;
        if (gt.IsNested() || gt.id() == LogicalTypeId::SQLNULL || gt.id() == LogicalTypeId::TIME_TZ || gt.id() == LogicalTypeId::BIT) return false;
        if (gt.id() == LogicalTypeId::VARCHAR || ExprRefsAnyVarcharCol(*an.groups[k])) { hvgk = true; key_bpr += 64ULL; }
        else key_bpr += (gt.id() == LogicalTypeId::HUGEINT || gt.id() == LogicalTypeId::UHUGEINT) ? 16ULL : 8ULL;
    }
    const LogicalTypeId k0id = (an.groups.size() == 1u && an.groups[0]) ? an.groups[0]->return_type.id() : LogicalTypeId::INVALID;
    const bool small_domain_1key = (k0id == LogicalTypeId::BOOLEAN || k0id == LogicalTypeId::TINYINT ||
                                    k0id == LogicalTypeId::UTINYINT || k0id == LogicalTypeId::SMALLINT || k0id == LogicalTypeId::USMALLINT);
    const bool tight_fixed = (t1 || (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && hr < plan::MemoryBoundedPolicy::kTightHeadroom6GiB)) && !small_domain_1key;
    if (!IsAggregateEligibleForChunkedVarchar(an, bprojs, false, t1) &&
        !(plan::MemoryBoundedPolicy::ShouldForceVarcharGroupKeyTopNPartition(hr, t2_ok) && hvgk) && !tight_fixed) return false;
    const uint64_t off = (tn.has_offset && tn.offset_val > 0LL) ? static_cast<uint64_t>(tn.offset_val) : 0ULL, lim = static_cast<uint64_t>(tn.limit_val);
    if (!lim) { out_table = gpu_micro::MakeEmptySchemaTable(tn.output_types, tn.output_bindings, state.device_id); return true; }
    if (lim > (1ULL << 20) || off > (1ULL << 20)) return false;
    const uint64_t bpr = std::max<uint64_t>(160ULL, key_bpr * 2ULL + static_cast<uint64_t>(an.expressions.size()) * 40ULL + 64ULL);
#ifdef TENZZA_PACKED_VARCHAR_130
    if (bch->kind == ExecNodeKind::SEQ_SCAN) {
        ops_detail::StoreScanSource src;
        if (scan_source_detail::ResolveStoreScanSourceCore(state, *bch, src) &&
            src.total_rows <= kProactiveChunkThreshold &&
            (hr == plan::MemoryBoundedPolicy::kHeadroomUnknown || src.total_rows < 4096ULL ||
             SaturatingMulU64(src.total_rows, bpr) <= hr / 2ULL)) return false;
    }
#endif

    DeviceTable base = ExecuteExecNode(state, *bch); EnsureHostTableUploadedToGpu(state, base);
    const uint64_t phr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool phr_known = (phr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    if (base.row_count <= kProactiveChunkThreshold &&
        (!phr_known || base.row_count < 4096ULL || SaturatingMulU64(base.row_count, bpr) <= phr / 2ULL)) return false;
    if (!plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(phr, t2_ok)) return false;

    const ExecNode &in_schema = *tn.children[0];
    ExecNode ptn;
    if (is_topn) {
        ptn = BuildChunkTopNNode(tn, lim + off);
        ptn.output_types = in_schema.output_types; ptn.output_bindings = in_schema.output_bindings;
    }
    ScopedDepthInc dg(t_chunked_agg_depth);
    ScopedSuppressDagCseGuard no_cse(state);
    std::vector<uint8_t> used; CollectChunkUsedCols(base, bprojs, &an, used);
    ScopedStoreRefPinGuard pin_g(base, used);

    DeviceBuffer owned_act; const int32_t *d_act = nullptr; uint64_t arows = 0ULL;
    ExtractActiveIdsOnce(state, base, owned_act, d_act, arows);
    if (!arows) { out_table = gpu_micro::MakeEmptySchemaTable(tn.output_types, tn.output_bindings, state.device_id); return true; }

    uint32_t np = plan::MemoryBoundedPolicy::ComputeTopNOverAggPartitions(phr, t2_ok);
    const uint64_t harness = SaturatingMulU64(arows, 5ULL);
    const uint64_t reserve = 256ULL << 20;
    const uint64_t net_hr = phr_known ? ((phr > reserve && phr - reserve > harness) ? (phr - reserve - harness) : 0ULL) : reserve;
    const uint64_t safe_sl = std::max<uint64_t>(64ULL << 20, net_hr / 3ULL);
    const uint32_t raw_np = CeilDivClampU32(SaturatingMulU64(arows, bpr), safe_sl);
    uint32_t scaled_np = (t1 && arows > 32000000ULL && (an.groups.size() >= 2u || key_bpr >= 8ULL)) ? 32u : 4u;
    while (scaled_np < raw_np && scaled_np < 64u) scaled_np <<= 1u;
    np = std::max<uint32_t>(np, scaled_np);
    if (phr_known && phr < (2560ULL << 20)) np = std::max<uint32_t>(np, 32u);
    else if (is_limit) np = std::max<uint32_t>(np, 16u);

    DeviceColumn part_u8;
    const bool use_pre_part = ((!phr_known || harness <= phr / 2ULL) &&
                               arows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
                               ComputePrePartitionIdsU8ForAgg(state, base, bprojs, an, d_act, arows, np, part_u8));
    DeviceBuffer d_local_rids;
    std::vector<DeviceTable> pks; pks.reserve(np);
    uint64_t limit_accum = 0ULL;
    const uint64_t limit_target = lim + off;
    for (uint32_t p = 0u; p < np; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::vector<ChunkAggSpecInfo> pi = infos; DeviceTable ap;
        if (use_pre_part) {
            const uint64_t pcnt = ops_detail::SelectPartitionRowIdsReuseOnGpu(state, part_u8, p, arows, d_local_rids, "ChunkedPartitionedTopN:part_sel");
            if (!pcnt) continue;
            DeviceColumn mapped_ids;
            const int32_t *part_ids = RemapActivePartitionIdsOnGpu(base, owned_act, d_act, arows, d_local_rids.As<int32_t>(), pcnt, mapped_ids);
            if (!ExecutePureDecomposableChunkedAgg(state, an, bprojs, base, pi, ap, 1u, 0u, part_ids, pcnt)) return false;
        } else {
            if (!ExecutePureDecomposableChunkedAgg(state, an, bprojs, base, pi, ap, np, p)) return false;
        }
        if (!ap.row_count) continue;
        for (size_t i = lprojs.size(); i > 0u; --i) ap = ExecuteProjectionNodeWithInput(state, *lprojs[i - 1u], std::move(ap));
        if (having_filter) { ap = ApplyHavingFilterChunked(state, *having_filter, std::move(ap)); if (!ap.row_count) continue; }
        for (size_t i = uprojs.size(); i > 0u; --i) ap = ExecuteProjectionNodeWithInput(state, *uprojs[i - 1u], std::move(ap));
        if (is_topn) {
            DeviceTable pt = ExecuteSortOrTopNNodeOnTable(state, ptn, std::move(ap));
            if (pt.row_count > 0ULL) pks.push_back(std::move(pt));
        } else {
            const uint64_t rem = (limit_target > limit_accum) ? (limit_target - limit_accum) : 0ULL;
            if (ap.row_count > rem) ap = SliceTable(ap, 0ULL, rem, state.device_id);
            limit_accum += ap.row_count;
            pks.push_back(std::move(ap));
            if (limit_accum >= limit_target) break;
        }
    }
    part_u8 = DeviceColumn(); d_local_rids.Reset();
    if (pks.empty()) {
        out_table = gpu_micro::MakeEmptySchemaTable(tn.output_types, tn.output_bindings, state.device_id);
    } else {
        DeviceTable cat = (pks.size() == 1u) ? std::move(pks[0]) : ConcatDeviceTablesOnGpu(state, pks, in_schema.output_types, in_schema.output_bindings);
        pks.clear();
        if (is_topn) out_table = ExecuteSortOrTopNNodeOnTable(state, tn, std::move(cat));
        else { out_table = SliceTable(cat, off, lim, state.device_id); out_table.bindings = tn.output_bindings; }
    }
    EmitChunkedAqeTrigger(state, an.phys_plan.pipeline_stage_id, "TopNOverAgg", "PartitionedChunkedTopNOverAgg", arows,
                          "AqeReason::LiveVramHeadroom (parts=" + std::to_string(np) + ")");
    return true;
}

} // namespace tenzza
} // namespace duckdb
