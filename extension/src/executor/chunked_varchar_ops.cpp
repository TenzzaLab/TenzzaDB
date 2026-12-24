// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Native GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions. Strict -std=c++11.

#include "executor/chunked_varchar_ops.hpp"

#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/execution/expression_executor.hpp"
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

struct ScopedDepthInc {
    int &ref;
    explicit ScopedDepthInc(int &r) : ref(r) { ++ref; }
    ~ScopedDepthInc() { --ref; }
};

struct ScopedStoreRefPinGuard {
    std::vector<std::pair<uint64_t, uint32_t>> pinned_cols;
    const TenzzaColumnStoreAPI *api;

    ScopedStoreRefPinGuard(const DeviceTable &tbl, const std::vector<uint8_t> &used_cols)
        : api(nullptr) {
#ifdef TENZZA_PACKED_VARCHAR_130
        api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (api == nullptr || api->set_table_pinned == nullptr || api->pinned_bytes == nullptr) {
            api = nullptr;
            return;
        }
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            if (c < used_cols.size() && used_cols[c] == 0u) continue;
            const DeviceColumn &col = tbl.columns[c];
            if (!col.IsStoreRef()) continue;
            const uint64_t before = api->pinned_bytes();
            uint64_t after = before;
            const uint32_t cid = col.ref_col_idx;
            if (api->set_table_pinned(col.ref_table_hash, &cid, 1u, 1, &after) == 0 &&
                after > before) {
                pinned_cols.push_back(std::make_pair(col.ref_table_hash, cid));
            }
        }
#else
        (void)tbl;
        (void)used_cols;
#endif
    }

    ~ScopedStoreRefPinGuard() {
        if (api == nullptr || api->set_table_pinned == nullptr) return;
        for (size_t i = 0u; i < pinned_cols.size(); ++i) {
            const uint32_t cid = pinned_cols[i].second;
            (void)api->set_table_pinned(pinned_cols[i].first, &cid, 1u, 0, nullptr);
        }
    }
};

bool ComputeKeyHashMaskModPOnGpu(ExecRuntimeState &state, const DeviceTable &chunk,
                                 const ExecNode &agg_node, uint32_t num_parts, uint32_t part_id,
                                 DeviceColumn &mask_out) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_concat == nullptr) return false;
    const size_t nk = agg_node.groups.size();
    if (nk == 0u || nk > 32u) return false;
    std::vector<DeviceColumn> eval_keys, flat_holders;
    std::vector<TenzzaColumnView> views;
    eval_keys.reserve(nk);
    flat_holders.reserve(nk);
    views.reserve(nk);
    char tags[32];
    for (size_t k = 0u; k < nk; ++k) {
        if (!agg_node.groups[k]) return false;
        eval_keys.push_back(
            EvaluateExprOnGpu(state, chunk, *agg_node.groups[k], ExprLoweringSite::GROUP_BY_KEY));
        const DeviceColumn *c = &eval_keys.back();
        const LogicalTypeId lid = c->logical_type.id();
        uint8_t tag = 0u;
        if (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) tag = 1u;
        else if (lid == LogicalTypeId::UHUGEINT) tag = 2u;
        else if (lid == LogicalTypeId::INTERVAL) tag = 3u;
        else if (lid == LogicalTypeId::DECIMAL) {
            const uint8_t w = DecimalType::GetWidth(c->logical_type);
            tag = (w <= 4u) ? 5u : ((w <= 9u) ? 6u : 0u);
        }
        tags[k] = static_cast<char>(tag);
        if (c->IsStoreRef() || c->IsTransientDict()) {
            flat_holders.push_back(MaterializeStoreRefToFlatOnGpu(*c, state.device_id));
            c = &flat_holders.back();
        }
        views.push_back(c->MakeView());
    }
    fused_stage_op::ScopedRawViewGuard raw_guard(state.device_id);
    const int32_t rc = sapi.string_concat(
        views.data(), static_cast<uint32_t>(views.size()),
        static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), tags, static_cast<uint32_t>(nk), 0u,
        &raw_guard.view, state.device_id);
    if (rc != TENZZA_STRING_OK || raw_guard.view.d_data == nullptr) return false;
    DeviceColumn hcol = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(
        raw_guard, LogicalType::UBIGINT, TENZZA_DTYPE_U64, state.device_id);

    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_BOOL);
    b.Col(0u, 0u, TENZZA_DTYPE_U64);
    b.ConstI64(1u, TENZZA_DTYPE_U64, static_cast<int64_t>(num_parts));
    b.Emit(TENZZA_EOP_MOD, 2u, 0u, 1u, 0u, TENZZA_DTYPE_U64);
    b.ConstI64(3u, TENZZA_DTYPE_U64, static_cast<int64_t>(part_id));
    b.Emit(TENZZA_EOP_EQUAL, 4u, 2u, 3u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> vm_in(1u, &hcol);
    mask_out = RunCompiledProgramOnGpu(state, b.prog, vm_in, LogicalType::BOOLEAN);
    return true;
}

bool ExprRefsAnyVarcharCol(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        return expr.return_type.id() == LogicalTypeId::VARCHAR;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsAnyVarcharCol(child)) found = true;
    });
    return found;
}

bool ExprRefsVarcharStoreRef(const DeviceTable &input, const Expression &expr, bool indexed_only) {
    size_t slot = 0u;
    if (fused_stage_op::ResolveBoundColSlot(input, expr, slot)) {
        const DeviceColumn &c = input.columns[slot];
        return c.dtype == TENZZA_DTYPE_VARCHAR &&
               (indexed_only ? c.IsIndexedStoreRef() : c.IsStoreRef());
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsVarcharStoreRef(input, child, indexed_only)) found = true;
    });
    return found;
}

bool AnalyzeVarcharTransformShape(const Expression &expr, bool &any_xform,
                                  bool &needs_proactive_chunk,
                                  const DeviceTable *input_opt = nullptr,
                                  bool force_tier1_chunked = false) {
    if (input_opt != nullptr && input_opt->row_count > kProactiveChunkThreshold &&
        ExprRefsVarcharStoreRef(*input_opt, expr, true)) {
        any_xform = true;
        needs_proactive_chunk = true;
    }
    if (!force_tier1_chunked && IsZeroIntermediateFusedVarcharExpr(expr)) {
        if (expr.return_type.id() == LogicalTypeId::VARCHAR) any_xform = true;
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        return expr.return_type.id() == LogicalTypeId::VARCHAR;
    }
    bool any_child_unshrunk = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (AnalyzeVarcharTransformShape(child, any_xform, needs_proactive_chunk, nullptr,
                                         force_tier1_chunked)) {
            any_child_unshrunk = true;
        }
    });

    if (expr.return_type.id() != LogicalTypeId::VARCHAR ||
        (cls != ExpressionClass::BOUND_FUNCTION && cls != ExpressionClass::BOUND_CAST &&
         cls != ExpressionClass::BOUND_CASE && cls != ExpressionClass::BOUND_OPERATOR) ||
        !ExprRefsAnyVarcharCol(expr)) {
        return false;
    }

    any_xform = true;
    bool is_shrinking = false, is_concat = false;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const std::string ln = CanonicalFuncName(expr.Cast<BoundFunctionExpression>());
        is_shrinking = (ln == "substring" || ln == "left" || ln == "right" || ln == "split_part" ||
                        ln == "regexp_extract");
        is_concat = (ln == "concat" || ln == "concat_ws" || ln == "||");
    }
    if (is_concat || force_tier1_chunked) {
        needs_proactive_chunk = true;
        return true;
    }
    if (is_shrinking) return false;
    if (any_child_unshrunk) {
        needs_proactive_chunk = true;
        return true;
    }
    return false;
}

DeviceTable SliceChunkTableOnGpu(ExecRuntimeState &state, const DeviceTable &src,
                                 const std::vector<uint8_t> &used_cols,
                                 const int32_t *d_active_ids_or_null, uint64_t chunk_offset,
                                 uint64_t &chunk_rows_inout) {
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    uint64_t adaptive_dummy = chunk_rows_inout;
    DeviceTable out;
    fused_stage_op::ExecuteChunkedWithAqeOverflowRetry(
        stage_ctx, chunk_rows_inout, adaptive_dummy, kMinChunkRows, 1ULL, "chunked_slice_gather",
        [&](uint64_t cur_n) {
            DeviceBuffer d_arange;
            const int32_t *d_ids =
                d_active_ids_or_null ? (d_active_ids_or_null + chunk_offset) : nullptr;
            if (d_ids == nullptr) {
                d_arange =
                    MakeArangeI32OnGpu(static_cast<int64_t>(chunk_offset), cur_n, state.device_id);
                d_ids = d_arange.As<int32_t>();
            }
            out = fused_stage_op::GatherCompactTableSubset(src, used_cols, d_ids, cur_n, true,
                                                           state.device_id);
        });
    return out;
}

bool HasBinaryVarcharCollationLocal(const LogicalType &t) {
    return t.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(t).empty();
}

struct SingleOpSliceSpec {
    TenzzaFusedStringChainDesc desc;
    std::string arg0;
    std::string arg1;
    bool const_null;
    SingleOpSliceSpec() : const_null(false) { std::memset(&desc, 0, sizeof(desc)); }
    void Sync() {
        desc.arg0_bytes = arg0.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg0.data());
        desc.arg0_len = static_cast<uint32_t>(arg0.size());
        desc.arg1_bytes = arg1.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg1.data());
        desc.arg1_len = static_cast<uint32_t>(arg1.size());
    }
};

bool MatchSingleOpDirectSlice(ClientContext *client_opt, const BoundFunctionExpression &fn,
                              SingleOpSliceSpec &out) {
    out = SingleOpSliceSpec();
    if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(fn.return_type) || fn.children.empty() || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(fn.children[0]->return_type)) {
        return false;
    }
    const std::string lname = CanonicalFuncName(fn);
    if ((lname == "lower" || lname == "upper") && fn.children.size() == 1u) {
        out.desc.chain_kind =
            (lname == "upper") ? TENZZA_STR_CHAIN_SLICE_UPPER : TENZZA_STR_CHAIN_SLICE_LOWER;
        return true;
    }
    if ((lname == "trim" || lname == "ltrim" || lname == "rtrim") &&
        (fn.children.size() == 1u || fn.children.size() == 2u)) {
        out.desc.trim_side_flags = (lname == "ltrim") ? 1u : ((lname == "rtrim") ? 2u : 3u);
        if (fn.children.size() == 1u) {
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_WS;
            return true;
        }
        bool cn = false;
        if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryVarcharCollationLocal(fn.children[1]->return_type) &&
            fused_stage_op::TryExtractConstVarcharOpt(client_opt, *fn.children[1], cn, out.arg0)) {
            out.const_null = cn;
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_CHARS;
            out.Sync();
            return true;
        }
        return false;
    }
    if (lname == "substring" && (fn.children.size() == 2u || fn.children.size() == 3u) &&
        fn.children[1]) {
        bool sn = false, ln = false;
        int64_t sp = 1LL, sl = -1LL;
        if (fused_stage_op::TryExtractConstInt64Opt(client_opt, *fn.children[1], sn, sp) &&
            (fn.children.size() == 2u ||
             (fn.children[2] &&
              fused_stage_op::TryExtractConstInt64Opt(client_opt, *fn.children[2], ln, sl)))) {
            out.const_null = sn || ln;
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR;
            out.desc.slice_mode = 0u;
            out.desc.start_pos = sp;
            out.desc.slice_len = (fn.children.size() == 2u) ? -1LL : (sl < 0LL ? 0LL : sl);
            return true;
        }
        return false;
    }
    if ((lname == "left" || lname == "right") && fn.children.size() == 2u && fn.children[1]) {
        bool nn = false;
        int64_t nv = 0LL;
        if (fused_stage_op::TryExtractConstInt64Opt(client_opt, *fn.children[1], nn, nv)) {
            out.const_null = nn;
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR;
            out.desc.slice_mode = (lname == "left") ? 1u : 2u;
            out.desc.slice_len = nv;
            return true;
        }
        return false;
    }
    if (lname == "replace" && fn.children.size() == 3u && fn.children[1] && fn.children[2] &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool fn_null = false, tn_null = false;
        if (fused_stage_op::TryExtractConstVarcharOpt(client_opt, *fn.children[1], fn_null,
                                                      out.arg0) &&
            fused_stage_op::TryExtractConstVarcharOpt(client_opt, *fn.children[2], tn_null,
                                                      out.arg1)) {
            out.const_null = fn_null || tn_null;
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_REPLACE;
            out.Sync();
            return true;
        }
        return false;
    }
    if (lname == "split_part" && fn.children.size() == 3u && fn.children[1] && fn.children[2] &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool dn = false, in = false;
        int64_t iv = 0LL;
        if (fused_stage_op::TryExtractConstVarcharOpt(client_opt, *fn.children[1], dn, out.arg0) &&
            fused_stage_op::TryExtractConstInt64Opt(client_opt, *fn.children[2], in, iv) &&
            (dn || in || iv != 0LL)) {
            out.const_null = dn || in;
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART;
            out.desc.start_pos = iv;
            out.Sync();
            return true;
        }
        return false;
    }
    return false;
}

bool MatchRegexpReplaceDirectSlice(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                   std::string &pat, std::string &rew, std::string &opts,
                                   bool &null_res) {
    if (CanonicalFuncName(fn) != "regexp_replace" ||
        (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(fn.return_type)) {
        return false;
    }
    opts.clear();
    null_res = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i] || fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR ||
            !HasBinaryVarcharCollationLocal(fn.children[i]->return_type)) {
            return false;
        }
        if (i == 0u) continue;
        bool is_n = false;
        std::string &val = (i == 1u) ? pat : ((i == 2u) ? rew : opts);
        if (!fused_stage_op::TryExtractConstVarcharOpt(client_opt, *fn.children[i], is_n, val)) {
            return false;
        }
        null_res = null_res || is_n;
    }
    if (null_res) return true;
    std::string fail_reason;
    return ValidateGeneralRegexpReplace(pat, rew, opts, fail_reason);
}

bool MatchSplitPartCoalesceDirectSlice(ClientContext *client_opt, const DeviceTable &base_table,
                                       const Expression &expr, SingleOpSliceSpec &out,
                                       size_t &col_idx_out) {
    const Expression *src_e = nullptr, *delim_e = nullptr, *idx_e = nullptr;
    if (!IsSplitPartCoalescePattern(expr, &src_e, &delim_e, &idx_e) || !src_e || !delim_e ||
        !idx_e || !fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *src_e, col_idx_out) ||
        base_table.columns[col_idx_out].has_nulls) {
        return false;
    }
    bool dn = false, in = false;
    int64_t iv = 0LL;
    if (!fused_stage_op::TryExtractConstVarcharOpt(client_opt, *delim_e, dn, out.arg0) ||
        !fused_stage_op::TryExtractConstInt64Opt(client_opt, *idx_e, in, iv) || dn || in ||
        iv == 0LL) {
        return false;
    }
    out.const_null = false;
    out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART;
    out.desc.start_pos = iv;
    out.Sync();
    return true;
}

bool CanDirectSliceExprLocal(const DeviceTable &base_table, const Expression &expr) {
    if (GetStringFusedChainFn() != nullptr) {
        SingleOpSliceSpec sp;
        size_t sp_col_idx = 0u;
        if (MatchSplitPartCoalesceDirectSlice(nullptr, base_table, expr, sp, sp_col_idx)) {
            return true;
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    size_t col_idx = 0u;
    if (CanEvalFusedStringChainOnStoreRef(base_table, fn, col_idx)) return true;
    SingleOpSliceSpec sp;
    if (GetStringFusedChainFn() != nullptr && MatchSingleOpDirectSlice(nullptr, fn, sp) &&
        fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *fn.children[0], col_idx)) {
        return true;
    }
    std::string pat, rew, opts;
    bool null_res = false;
    return GetStringRegexpReplaceFn() != nullptr && !fn.children.empty() && fn.children[0] &&
           MatchRegexpReplaceDirectSlice(nullptr, fn, pat, rew, opts, null_res) &&
           fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *fn.children[0], col_idx);
}

bool TryEvalDirectSliceExprLocal(ExecRuntimeState &state, const DeviceTable &base_table,
                                 const Expression &expr, uint64_t row_offset, uint64_t row_count,
                                 DeviceColumn &out_col) {
    if (GetStringFusedChainFn() != nullptr) {
        SingleOpSliceSpec sp;
        size_t sp_col_idx = 0u;
        if (MatchSplitPartCoalesceDirectSlice(&state.exec_ctx.client, base_table, expr, sp,
                                              sp_col_idx)) {
            sp.desc.slice_row_offset = row_offset;
            sp.desc.slice_row_count = row_count;
            return TryRunFusedChainDescOnGpu(state, base_table.columns[sp_col_idx], sp.desc,
                                             expr.return_type, TENZZA_DTYPE_VARCHAR,
                                             "str.slice_stream", out_col);
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (TryEvalFusedStringChainSliceOnGpu(state, base_table, fn, row_offset, row_count, out_col)) {
        return true;
    }
    size_t col_idx = 0u;
    SingleOpSliceSpec sp;
    if (GetStringFusedChainFn() != nullptr &&
        MatchSingleOpDirectSlice(&state.exec_ctx.client, fn, sp) &&
        fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *fn.children[0], col_idx)) {
        if (sp.const_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
            return true;
        }
        sp.desc.slice_row_offset = row_offset;
        sp.desc.slice_row_count = row_count;
        return TryRunFusedChainDescOnGpu(state, base_table.columns[col_idx], sp.desc, fn.return_type,
                                         TENZZA_DTYPE_VARCHAR, "str.slice_stream", out_col);
    }
    std::string pat, rew, opts;
    bool null_res = false;
    if (GetStringRegexpReplaceFn() != nullptr && !fn.children.empty() && fn.children[0] &&
        MatchRegexpReplaceDirectSlice(&state.exec_ctx.client, fn, pat, rew, opts, null_res) &&
        fused_stage_op::ResolveDirectStoreRefVarcharCol(base_table, *fn.children[0], col_idx)) {
        if (null_res) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
            return true;
        }
        return TryRunGeneralRegexpReplaceSliceOnGpu(state, base_table.columns[col_idx], pat, rew,
                                                    opts, row_offset, row_count, fn.return_type,
                                                    out_col);
    }
    return false;
}

struct DirectBottomProjPlan {
    bool enabled;
    bool any_non_direct;
    std::vector<uint8_t> direct_mask;
    std::vector<uint8_t> fallback_used_cols;
    DirectBottomProjPlan() : enabled(false), any_non_direct(false) {}
};

DirectBottomProjPlan PrepareDirectBottomProjPlan(ExecRuntimeState &state,
                                                 const DeviceTable &base_table,
                                                 const std::vector<const ExecNode *> &proj_chain,
                                                 const int32_t *d_active_ids) {
    DirectBottomProjPlan plan;
    plan.fallback_used_cols.assign(base_table.columns.size(), 0u);
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    if (d_active_ids != nullptr || proj_chain.empty() || proj_chain.back() == nullptr ||
        !fused_stage_op::ResolveStringExecPolicy(stage_ctx).allow_direct_slice_stream) {
        return plan;
    }
    const ExecNode &bp = *proj_chain.back();
    plan.direct_mask.assign(bp.expressions.size(), 0u);
    for (size_t i = 0u; i < bp.expressions.size(); ++i) {
        if (bp.expressions[i] && CanDirectSliceExprLocal(base_table, *bp.expressions[i])) {
            plan.direct_mask[i] = 1u;
            plan.enabled = true;
        } else {
            plan.any_non_direct = true;
            if (bp.expressions[i]) {
                fused_stage_op::CollectExprColRefs(base_table, *bp.expressions[i],
                                                   plan.fallback_used_cols);
            }
        }
    }
    return plan;
}

bool EvalBottomProjDirectSliceChunk(ExecRuntimeState &state, const DeviceTable &base_table,
                                    const ExecNode &bottom_proj, const DirectBottomProjPlan &plan,
                                    uint64_t pos, uint64_t &want_inout, DeviceTable &proj_out) {
    DeviceTable slice_tbl;
    if (plan.any_non_direct) {
        slice_tbl = SliceChunkTableOnGpu(state, base_table, plan.fallback_used_cols, nullptr, pos,
                                         want_inout);
    }
    const uint64_t cur_n = want_inout;
    proj_out = DeviceTable();
    proj_out.row_count = cur_n;
    proj_out.device_id = state.device_id;
    proj_out.bindings = bottom_proj.output_bindings;
    proj_out.columns.reserve(bottom_proj.expressions.size());
    for (size_t i = 0u; i < bottom_proj.expressions.size(); ++i) {
        const Expression &e = *bottom_proj.expressions[i];
        if (i < plan.direct_mask.size() && plan.direct_mask[i] != 0u) {
            DeviceColumn col;
            if (TryEvalDirectSliceExprLocal(state, base_table, e, pos, cur_n, col)) {
                proj_out.columns.push_back(std::move(col));
                continue;
            }
            std::vector<uint8_t> one_used(base_table.columns.size(), 0u);
            fused_stage_op::CollectExprColRefs(base_table, e, one_used);
            uint64_t tmp_n = cur_n;
            DeviceTable one_slice =
                SliceChunkTableOnGpu(state, base_table, one_used, nullptr, pos, tmp_n);
            if (tmp_n != cur_n) return false;
            proj_out.columns.push_back(
                EvaluateExprOnGpu(state, one_slice, e, ExprLoweringSite::PROJECTION));
        } else {
            proj_out.columns.push_back(
                EvaluateExprOnGpu(state, slice_tbl, e, ExprLoweringSite::PROJECTION));
        }
    }
    return true;
}

DeviceTable EvalProjectedChunkOnGpu(ExecRuntimeState &state, const DeviceTable &base_table,
                                    const std::vector<const ExecNode *> &proj_chain,
                                    const DirectBottomProjPlan &direct_plan,
                                    const std::vector<uint8_t> &used_cols,
                                    const int32_t *d_active_ids, uint64_t pos,
                                    uint64_t &want_inout) {
    DeviceTable chunk;
    size_t start_proj = proj_chain.size();
    if (direct_plan.enabled &&
        EvalBottomProjDirectSliceChunk(state, base_table, *proj_chain.back(), direct_plan, pos,
                                       want_inout, chunk)) {
        start_proj = proj_chain.size() - 1u;
    } else {
        chunk = SliceChunkTableOnGpu(state, base_table, used_cols, d_active_ids, pos, want_inout);
    }
    for (size_t p = start_proj; p > 0u; --p) {
        chunk = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(chunk));
    }
    return chunk;
}

ExecNode BuildChunkTopNNode(const ExecNode &topn_node, uint64_t keep_rows) {
    ExecNode sub;
    sub.kind = ExecNodeKind::TOP_N;
    sub.has_limit = true;
    sub.limit_val = static_cast<int64_t>(keep_rows);
    sub.has_offset = false;
    sub.offset_val = 0LL;
    sub.output_types = topn_node.output_types;
    sub.output_bindings = topn_node.output_bindings;
    sub.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        ExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression =
            topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        sub.orders.push_back(std::move(os));
    }
    return sub;
}

uint64_t TableVarcharBytes(const DeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].dtype == TENZZA_DTYPE_VARCHAR && tbl.columns[c].IsFlat()) {
            total += tbl.columns[c].byte_count;
        }
    }
    return total;
}

uint64_t TableAllocatedVramBytes(const DeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        const DeviceColumn &col = tbl.columns[c];
        total += col.data.SizeBytes() + col.offsets.SizeBytes() + col.lengths.SizeBytes() +
                 col.valid_bits.SizeBytes() + col.indexed_row_ids.SizeBytes();
    }
    return total;
}

void TrimOversizedFlatVarcharSlack(DeviceTable &tbl, int32_t device_id) {
    if (tbl.row_count == 0ULL) return;
    DeviceBuffer arange;
    bool have_arange = false;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        DeviceColumn &col = tbl.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR && col.IsFlat() &&
            col.data.SizeBytes() >= kSlackTrimMinAllocBytes &&
            col.byte_count * 2ULL < col.data.SizeBytes()) {
            if (!have_arange) {
                arange = MakeArangeI32OnGpu(0LL, tbl.row_count, device_id);
                have_arange = true;
            }
            col = GatherColumn(col, arange.As<int32_t>(), tbl.row_count, false, device_id);
        }
    }
}

bool EvalChunkedFixedExprCore(ExecRuntimeState &state, const DeviceTable &input,
                              const Expression &expr, ExprLoweringSite site,
                              DeviceColumn &out_col) {
    TenzzaDType out_dt = TENZZA_DTYPE_I64;
    if (expr.return_type.id() == LogicalTypeId::VARCHAR ||
        !TryMapLogicalTypeToBridgeDType(expr.return_type, out_dt)) {
        return false;
    }
    std::vector<uint8_t> used_cols(input.columns.size(), 0u);
    fused_stage_op::CollectExprColRefs(input, expr, used_cols);
    if (std::find(used_cols.begin(), used_cols.end(), static_cast<uint8_t>(1u)) == used_cols.end()) {
        return false;
    }

    ScopedDepthInc fixed_depth_guard(t_chunked_fixed_depth);
    ScopedStoreRefPinGuard pin_guard(input, used_cols);
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const bool direct_expr_slice =
        (stage_ctx.EffectiveTier() != ExecutionTier::Tier1Base) &&
        CanDirectSliceExprLocal(input, expr);
    std::vector<DeviceTable> chunk_outputs;
    const uint64_t init_chunk = plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(
        QueryLiveArbitratorHeadroomBytes(state.device_id), input.row_count);

    fused_stage_op::StreamChunkedRowsWithOverflowRetry(
        stage_ctx, input.row_count, init_chunk, kMinChunkRows, 1ULL, "chunked_fixed_expr",
        [&](uint64_t pos, uint64_t &cur_n) {
            DeviceColumn chunk_col;
            if (!direct_expr_slice ||
                !TryEvalDirectSliceExprLocal(state, input, expr, pos, cur_n, chunk_col)) {
                DeviceTable chunk_in =
                    SliceChunkTableOnGpu(state, input, used_cols, nullptr, pos, cur_n);
                chunk_col = EvaluateExprOnGpu(state, chunk_in, expr, site);
            }
            DeviceTable one_col;
            one_col.row_count = chunk_col.row_count;
            one_col.device_id = state.device_id;
            one_col.bindings.push_back(ColumnBinding(0, 0));
            one_col.columns.push_back(std::move(chunk_col));
            chunk_outputs.push_back(std::move(one_col));
        });

    vector<LogicalType> out_types(1, expr.return_type);
    vector<ColumnBinding> out_bindings(1, ColumnBinding(0, 0));
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, chunk_outputs, out_types, out_bindings);
    if (merged.columns.size() != 1u) return false;
    out_col = std::move(merged.columns[0]);
    return true;
}

enum ChunkAggDecompKind {
    CHUNK_AGG_COUNT_LIKE = 0,
    CHUNK_AGG_SUM = 1,
    CHUNK_AGG_MIN = 2,
    CHUNK_AGG_MAX = 3,
    CHUNK_AGG_AVG = 4,
};

struct ChunkAggSpecInfo {
    ChunkAggDecompKind kind;
    LogicalType final_type;
    size_t partial_col_a;
    size_t partial_col_b;
    ChunkAggSpecInfo()
        : kind(CHUNK_AGG_COUNT_LIKE), final_type(LogicalType::BIGINT), partial_col_a(0u),
          partial_col_b(0u) {}
};

bool TryClassifySingleDecomposableAgg(const Expression &expr, ChunkAggSpecInfo &info_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
    const BoundAggregateExpression &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
    const std::string lname = CanonicalFuncName(agg);
    info_out = ChunkAggSpecInfo();
    info_out.final_type = agg.return_type;
    if (lname == "count_star" || lname == "count") info_out.kind = CHUNK_AGG_COUNT_LIKE;
    else if (lname == "sum" || lname == "sum_no_overflow") info_out.kind = CHUNK_AGG_SUM;
    else if (lname == "min") info_out.kind = CHUNK_AGG_MIN;
    else if (lname == "max") info_out.kind = CHUNK_AGG_MAX;
    else if (lname == "avg" && agg.children.size() == 1u && agg.children[0]) {
        info_out.kind = CHUNK_AGG_AVG;
    } else {
        return false;
    }
    return true;
}

bool AnalyzeDecomposableAggs(const ExecNode &agg_node, std::vector<ChunkAggSpecInfo> &infos_out) {
    infos_out.clear();
    if (agg_node.has_grouping_sets || agg_node.has_extended_aggs) return false;
    infos_out.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        ChunkAggSpecInfo info;
        if (!agg_node.expressions[a] ||
            !TryClassifySingleDecomposableAgg(*agg_node.expressions[a], info)) {
            return false;
        }
        infos_out.push_back(info);
    }
    return true;
}

DeviceColumn ComputeSafeAvgDivisionOnGpu(ExecRuntimeState &state, const DeviceColumn &sum_f64,
                                         const DeviceColumn &cnt_i64_or_i128) {
    DeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64_or_i128, LogicalType::DOUBLE);
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_F64);
    b.Col(0u, 0u, TENZZA_DTYPE_F64);
    b.Col(1u, 1u, TENZZA_DTYPE_F64);
    b.ConstF64(2u, 0.0);
    b.ConstF64(3u, 1.0);
    b.Emit(TENZZA_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TENZZA_DTYPE_BOOL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TENZZA_DTYPE_F64);
    b.Emit(TENZZA_EOP_DIVIDE, 6u, 0u, 5u, 0u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins = {&sum_f64, &cnt_f64};
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::DOUBLE);
}

void ExtractActiveIdsOnce(ExecRuntimeState &state, const DeviceTable &base_table,
                          DeviceBuffer &owned_ids_out, const int32_t *&ids_ptr_out,
                          uint64_t &active_rows_out) {
    const uint32_t *u32_ids = nullptr;
    if (fused_stage_op::ResolveActiveFilterRowIdsOnGpu(state, base_table, owned_ids_out, u32_ids,
                                                       active_rows_out,
                                                       "ChunkedVarcharOps:select_nonzero")) {
        ids_ptr_out = reinterpret_cast<const int32_t *>(u32_ids);
    } else {
        ids_ptr_out = nullptr;
        active_rows_out = base_table.row_count;
    }
}

const ExecNode *CollectLinearProjChain(const ExecNode *cur,
                                       std::vector<const ExecNode *> &projs_out) {
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && projs_out.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        projs_out.push_back(cur);
        cur = cur->children[0].get();
    }
    return cur;
}

} // namespace

uint64_t QueryLiveArbitratorHeadroomBytes(int32_t device_id) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.mem_arbitrator_stats == nullptr) {
        return std::numeric_limits<uint64_t>::max();
    }
    TenzzaMemoryArbitratorStats st;
    std::memset(&st, 0, sizeof(st));
    if (papi.mem_arbitrator_stats(device_id, &st) != TENZZA_OK || st.effective_budget_bytes == 0ULL) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t used = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
    return (st.effective_budget_bytes > used) ? (st.effective_budget_bytes - used) : 0ULL;
}

bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested,
                                     bool force_tier1_chunked) {
    bool any_xform = false, needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive, nullptr,
                                       force_tier1_chunked);
    return require_non_shrinking_or_nested ? needs_proactive : any_xform;
}

bool TryEvalChunkedFixedExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    if (t_chunked_fixed_depth > 0 || input.row_count <= kProactiveChunkThreshold ||
        expr.return_type.id() == LogicalTypeId::VARCHAR ||
        !ExprRefsVarcharStoreRef(input, expr, false)) {
        return false;
    }
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    if (stage_ctx.EffectiveTier() == ExecutionTier::Tier1Base) {
        return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
    }
    bool any_xform = false, needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive, &input, false);
    if (!needs_proactive && any_xform &&
        plan::MemoryBoundedPolicy::ShouldForceChunkedFixedExprOverVarchar(
            QueryLiveArbitratorHeadroomBytes(state.device_id), true, any_xform)) {
        needs_proactive = true;
    }
    return needs_proactive && EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool TryEvalChunkedFixedExprOnGpuFallback(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &expr, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (t_chunked_fixed_depth > 0 || input.row_count <= kMinChunkRows ||
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool IsAggregateEligibleForChunkedVarchar(const ExecNode &agg_node,
                                          const std::vector<const ExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested,
                                          bool force_tier1_chunked) {
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) return false;
    auto expr_eligible = [&](const Expression &e) -> bool {
        return ExprHasComputedVarcharTransform(e, require_non_shrinking_or_nested,
                                               force_tier1_chunked) ||
               (force_tier1_chunked && ExprRefsAnyVarcharCol(e));
    };
    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        if (!proj_chain[p]) continue;
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i) {
            if (proj_chain[p]->expressions[i] && expr_eligible(*proj_chain[p]->expressions[i])) {
                return true;
            }
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] && expr_eligible(*agg_node.groups[k])) return true;
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] && expr_eligible(*agg_node.expressions[a])) return true;
    }
    return false;
}

static bool ExecutePureDecomposableChunkedAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                              const std::vector<const ExecNode *> &proj_chain,
                                              const DeviceTable &base_table,
                                              std::vector<ChunkAggSpecInfo> &infos,
                                              DeviceTable &out_table, uint32_t hash_num_parts = 1u,
                                              uint32_t hash_part_id = 0u) {
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const ExecNode *bp = proj_chain.back();
        for (size_t i = 0u; i < bp->expressions.size(); ++i) {
            if (bp->expressions[i]) {
                fused_stage_op::CollectExprColRefs(base_table, *bp->expressions[i], used_cols);
            }
        }
    } else {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (agg_node.groups[k]) {
                fused_stage_op::CollectExprColRefs(base_table, *agg_node.groups[k], used_cols);
            }
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (agg_node.expressions[a]) {
                fused_stage_op::CollectExprColRefs(base_table, *agg_node.expressions[a], used_cols);
            }
        }
    }

    ExecNode partial_node, merge_node;
    partial_node.kind = merge_node.kind = ExecNodeKind::AGGREGATE;
    partial_node.groups.reserve(num_keys);
    merge_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        partial_node.groups.push_back(agg_node.groups[k]->Copy());
        merge_node.groups.push_back(make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k));
        partial_node.output_types.push_back(agg_node.output_types[k]);
        merge_node.output_types.push_back(agg_node.output_types[k]);
        partial_node.output_bindings.push_back(ColumnBinding(0, k));
        merge_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    size_t next_pcol = num_keys;
    std::vector<uint8_t> merge_cast_to_bigint;
    auto push_merge_agg = [&](const BoundAggregateExpression &orig, const char *mname,
                              const LogicalType &in_t, const LogicalType &ret_t, size_t pcol,
                              uint8_t cast_i64) {
        unique_ptr<Expression> m_u = orig.Copy();
        BoundAggregateExpression &m = m_u->Cast<BoundAggregateExpression>();
        m.function.name = mname;
        m.return_type = ret_t;
        m.filter.reset();
        m.children.clear();
        m.children.push_back(make_uniq<BoundReferenceExpression>(in_t, pcol));
        merge_node.expressions.push_back(std::move(m_u));
        merge_node.output_types.push_back(ret_t);
        merge_node.output_bindings.push_back(ColumnBinding(0, pcol));
        merge_cast_to_bigint.push_back(cast_i64);
    };

    for (size_t a = 0u; a < num_aggs; ++a) {
        const BoundAggregateExpression &orig =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        ChunkAggSpecInfo &info = infos[a];
        if (info.kind == CHUNK_AGG_AVG) {
            unique_ptr<Expression> psum_u = orig.Copy();
            BoundAggregateExpression &psum = psum_u->Cast<BoundAggregateExpression>();
            psum.function.name = "sum";
            psum.return_type = LogicalType::DOUBLE;
            if (psum.children[0]->return_type.id() != LogicalTypeId::DOUBLE) {
                psum.children[0] = BoundCastExpression::AddCastToType(
                    state.exec_ctx.client, std::move(psum.children[0]), LogicalType::DOUBLE);
            }
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(std::move(psum_u));
            partial_node.output_types.push_back(LogicalType::DOUBLE);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            unique_ptr<Expression> pcnt_u = orig.Copy();
            BoundAggregateExpression &pcnt = pcnt_u->Cast<BoundAggregateExpression>();
            pcnt.function.name = "count";
            pcnt.return_type = LogicalType::BIGINT;
            info.partial_col_b = next_pcol++;
            partial_node.expressions.push_back(std::move(pcnt_u));
            partial_node.output_types.push_back(LogicalType::BIGINT);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));

            push_merge_agg(orig, "sum", LogicalType::DOUBLE, LogicalType::DOUBLE,
                           info.partial_col_a, 0u);
            push_merge_agg(orig, "sum", LogicalType::BIGINT, LogicalType::HUGEINT,
                           info.partial_col_b, 1u);
        } else {
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(orig.Copy());
            partial_node.output_types.push_back(orig.return_type);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
            if (info.kind == CHUNK_AGG_COUNT_LIKE) {
                push_merge_agg(orig, "sum", orig.return_type, LogicalType::HUGEINT,
                               info.partial_col_a, 1u);
            } else {
                const char *mname = (info.kind == CHUNK_AGG_SUM)
                                        ? "sum"
                                        : ((info.kind == CHUNK_AGG_MIN) ? "min" : "max");
                push_merge_agg(orig, mname, orig.return_type, orig.return_type, info.partial_col_a,
                               0u);
            }
        }
    }

    auto normalize_merged_partial = [&](DeviceTable &merged) {
        for (size_t i = 0u; i < merge_cast_to_bigint.size(); ++i) {
            if (merge_cast_to_bigint[i] != 0u) {
                const size_t col_i = num_keys + i;
                merged.columns[col_i] =
                    CastColumnOnGpu(state, merged.columns[col_i], LogicalType::BIGINT);
            }
        }
        merged.bindings = partial_node.output_bindings;
    };

    DeviceBuffer owned_active_ids;
    const int32_t *d_active_ids = nullptr;
    uint64_t active_rows = 0ULL;
    ExtractActiveIdsOnce(state, base_table, owned_active_ids, d_active_ids, active_rows);

    if (active_rows == 0ULL) {
        if (num_keys > 0u) {
            out_table = fused_stage_op::MakeEmptyTableFromSchema(
                agg_node.output_types, agg_node.output_bindings, state.device_id);
            return true;
        }
        vector<LogicalType> base_types;
        base_types.reserve(base_table.columns.size());
        for (size_t c = 0u; c < base_table.columns.size(); ++c) {
            base_types.push_back(base_table.columns[c].logical_type);
        }
        DeviceTable empty_in =
            fused_stage_op::MakeEmptyTableFromSchema(base_types, base_table.bindings, state.device_id);
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            empty_in =
                ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(empty_in));
        }
        out_table = ExecuteAggregateNodeOnTable(state, agg_node, std::move(empty_in));
        return true;
    }

    const DirectBottomProjPlan direct_plan =
        PrepareDirectBottomProjPlan(state, base_table, proj_chain, d_active_ids);

    struct PartialTier {
        DeviceTable tbl;
        uint64_t alloc_bytes;
        uint64_t vbytes;
        PartialTier() : alloc_bytes(0ULL), vbytes(0ULL) {}
        PartialTier(PartialTier &&) = default;
        PartialTier &operator=(PartialTier &&) = default;
        PartialTier(const PartialTier &) = delete;
        PartialTier &operator=(const PartialTier &) = delete;
    };
    std::vector<PartialTier> tiers;
    uint64_t tiers_vbytes = 0ULL, tiers_alloc_bytes = 0ULL;

    auto merge_top_two_tiers = [&]() {
        PartialTier right = std::move(tiers.back());
        tiers.pop_back();
        PartialTier left = std::move(tiers.back());
        tiers.pop_back();
        const uint64_t sub_a = right.alloc_bytes + left.alloc_bytes;
        const uint64_t sub_v = right.vbytes + left.vbytes;
        tiers_alloc_bytes = (tiers_alloc_bytes >= sub_a) ? (tiers_alloc_bytes - sub_a) : 0ULL;
        tiers_vbytes = (tiers_vbytes >= sub_v) ? (tiers_vbytes - sub_v) : 0ULL;

        std::vector<DeviceTable> pair_vec;
        pair_vec.reserve(2u);
        pair_vec.push_back(std::move(left.tbl));
        pair_vec.push_back(std::move(right.tbl));
        DeviceTable cat = ConcatDeviceTablesOnGpu(
            state, pair_vec, partial_node.output_types, partial_node.output_bindings);
        pair_vec.clear();
        DeviceTable compacted = ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
        cat = DeviceTable();
        normalize_merged_partial(compacted);
        TrimOversizedFlatVarcharSlack(compacted, state.device_id);

        PartialTier merged_tier;
        merged_tier.vbytes = TableVarcharBytes(compacted);
        merged_tier.alloc_bytes = TableAllocatedVramBytes(compacted);
        merged_tier.tbl = std::move(compacted);
        tiers_vbytes += merged_tier.vbytes;
        tiers_alloc_bytes += merged_tier.alloc_bytes;
        tiers.push_back(std::move(merged_tier));
    };

    ScopedStoreRefPinGuard pin_guard(base_table, used_cols);
    const uint64_t init_headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    uint64_t init_chunk_cap = kDefaultChunkRows;
    uint64_t eff_merge_hard_bytes = kGeometricMergeHardBytes;
    if (init_headroom < (5ULL << 30)) {
        init_chunk_cap = (init_headroom < (2ULL << 30))
                             ? 524288ULL
                             : ((init_headroom < (3584ULL << 20)) ? 1048576ULL : 2097152ULL);
        eff_merge_hard_bytes = std::min<uint64_t>(
            kGeometricMergeHardBytes, std::max<uint64_t>(128ULL << 20, init_headroom / 6ULL));
    }

    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(init_chunk_cap, active_rows);

    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        bool hash_abort = false;
        fused_stage_op::ExecuteChunkedWithAqeOverflowRetry(
            stage_ctx, want, adaptive_chunk, kMinChunkRows, 1ULL, "chunked_varchar_agg",
            [&](uint64_t &cur_n) {
                DeviceTable chunk = EvalProjectedChunkOnGpu(
                    state, base_table, proj_chain, direct_plan, used_cols, d_active_ids, pos,
                    cur_n);
                if (hash_num_parts > 1u && chunk.row_count > 0ULL) {
                    DeviceColumn pmask;
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    if (!ComputeKeyHashMaskModPOnGpu(state, chunk, agg_node, hash_num_parts,
                                                     hash_part_id, pmask) ||
                        !papi.library_loaded || papi.select_nonzero == nullptr) {
                        hash_abort = true;
                        return;
                    }
                    DeviceBuffer d_pids(chunk.row_count * sizeof(uint32_t), state.device_id);
                    uint64_t pcnt = 0ULL;
                    if (papi.select_nonzero(pmask.data.As<uint8_t>(), nullptr, chunk.row_count,
                                            d_pids.As<uint32_t>(), &pcnt, state.device_id) !=
                        TENZZA_PRIM_OK) {
                        hash_abort = true;
                        return;
                    }
                    if (pcnt == 0ULL) return;
                    if (pcnt < chunk.row_count) {
                        chunk =
                            GatherTable(chunk, d_pids.As<int32_t>(), pcnt, false, state.device_id);
                    }
                }
                DeviceTable p_tbl =
                    ExecuteAggregateNodeOnTable(state, partial_node, std::move(chunk));
                if (p_tbl.row_count > 0ULL) {
                    TrimOversizedFlatVarcharSlack(p_tbl, state.device_id);
                    PartialTier tier;
                    tier.vbytes = TableVarcharBytes(p_tbl);
                    tier.alloc_bytes = TableAllocatedVramBytes(p_tbl);
                    tier.tbl = std::move(p_tbl);
                    tiers_vbytes += tier.vbytes;
                    tiers_alloc_bytes += tier.alloc_bytes;
                    tiers.push_back(std::move(tier));
                }
            });
        if (hash_abort) return false;
        pos += want;
        adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);

        if (num_keys > 0u) {
            while (tiers.size() >= 2u) {
                const PartialTier &prev = tiers[tiers.size() - 2u];
                const PartialTier &top = tiers[tiers.size() - 1u];
                const bool size_balanced =
                    (top.alloc_bytes * 2ULL >= prev.alloc_bytes) &&
                    (top.alloc_bytes >= kGeometricMergeMinVBytes ||
                     top.vbytes >= kGeometricMergeMinVBytes || tiers.size() >= 4u);
                const bool over_cap = (tiers_alloc_bytes >= eff_merge_hard_bytes) ||
                                      (tiers_vbytes >= eff_merge_hard_bytes) ||
                                      (tiers.size() >= 10u);
                if (!size_balanced && !over_cap) break;
                merge_top_two_tiers();
            }
        } else if (tiers.size() >= 16u) {
            while (tiers.size() >= 2u) merge_top_two_tiers();
        }
    }

    if (tiers.empty()) {
        out_table = fused_stage_op::MakeEmptyTableFromSchema(
            agg_node.output_types, agg_node.output_bindings, state.device_id);
        return true;
    }
    while (tiers.size() >= 2u) merge_top_two_tiers();
    DeviceTable merged = std::move(tiers[0].tbl);
    tiers.clear();

    DeviceTable final_tbl;
    final_tbl.row_count = merged.row_count;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = agg_node.output_bindings;
    final_tbl.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) final_tbl.columns.push_back(std::move(merged.columns[k]));
    for (size_t a = 0u; a < num_aggs; ++a) {
        const ChunkAggSpecInfo &info = infos[a];
        DeviceColumn col =
            (info.kind == CHUNK_AGG_AVG)
                ? ComputeSafeAvgDivisionOnGpu(state, merged.columns[info.partial_col_a],
                                              merged.columns[info.partial_col_b])
                : std::move(merged.columns[info.partial_col_a]);
        if (col.logical_type != info.final_type) col = CastColumnOnGpu(state, col, info.final_type);
        final_tbl.columns.push_back(std::move(col));
    }
    out_table = std::move(final_tbl);
    return true;
}

bool TryExecuteChunkedVarcharAggregateOnBase(ExecRuntimeState &state, const ExecNode &agg_node,
                                             const std::vector<const ExecNode *> &proj_chain,
                                             const DeviceTable &base_table,
                                             DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0) return false;
    ScopedDepthInc depth_guard(t_chunked_agg_depth);

    std::vector<ChunkAggSpecInfo> infos;
    if (AnalyzeDecomposableAggs(agg_node, infos)) {
        return ExecutePureDecomposableChunkedAgg(state, agg_node, proj_chain, base_table, infos,
                                                 out_table);
    }
    if (!proj_chain.empty() || agg_node.has_grouping_sets || agg_node.has_extended_aggs ||
        agg_node.expressions.empty()) {
        return false;
    }
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    std::vector<size_t> decomp_idx, non_decomp_idx;
    std::vector<ChunkAggSpecInfo> decomp_infos;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        ChunkAggSpecInfo info;
        if (TryClassifySingleDecomposableAgg(*agg_node.expressions[a], info)) {
            decomp_idx.push_back(a);
            decomp_infos.push_back(info);
        } else {
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            if (ExprRefsAnyVarcharCol(agg) || (agg.filter && ExprRefsAnyVarcharCol(*agg.filter))) {
                return false;
            }
            non_decomp_idx.push_back(a);
        }
    }
    if (decomp_idx.empty() || non_decomp_idx.empty()) return false;

    auto build_sub_agg = [&](const std::vector<size_t> &indices) -> ExecNode {
        ExecNode sub;
        sub.kind = ExecNodeKind::AGGREGATE;
        for (size_t k = 0u; k < num_keys; ++k) {
            sub.groups.push_back(agg_node.groups[k]->Copy());
            sub.output_types.push_back(agg_node.output_types[k]);
            sub.output_bindings.push_back(ColumnBinding(0, k));
        }
        for (size_t i = 0u; i < indices.size(); ++i) {
            const size_t a = indices[i];
            sub.expressions.push_back(agg_node.expressions[a]->Copy());
            sub.output_types.push_back(agg_node.output_types[num_keys + a]);
            sub.output_bindings.push_back(ColumnBinding(0, num_keys + i));
        }
        return sub;
    };

    ExecNode non_decomp_node = build_sub_agg(non_decomp_idx);
    ExecNode decomp_node = build_sub_agg(decomp_idx);

    DeviceTable res_non_decomp;
    try {
        res_non_decomp =
            ExecuteAggregateNodeOnTable(state, non_decomp_node, ShareTable(base_table));
    } catch (const FlatVarcharOverflowException &) {
        return false;
    }
    DeviceTable res_decomp;
    std::vector<const ExecNode *> empty_projs;
    if (!ExecutePureDecomposableChunkedAgg(state, decomp_node, empty_projs, base_table,
                                           decomp_infos, res_decomp)) {
        return false;
    }
    if (res_non_decomp.row_count != res_decomp.row_count) {
        throw InternalException("Mixed chunked aggregate group count mismatch");
    }

    if (num_keys > 0u && res_decomp.row_count > 1ULL) {
        auto sort_by_keys = [&](const ExecNode &sub_node, DeviceTable tbl) -> DeviceTable {
            ExecNode ord;
            ord.kind = ExecNodeKind::ORDER_BY;
            ord.output_types = sub_node.output_types;
            ord.output_bindings = sub_node.output_bindings;
            for (size_t k = 0u; k < num_keys; ++k) {
                ExecOrderSpec os;
                os.type = OrderType::ASCENDING;
                os.null_order = OrderByNullType::NULLS_FIRST;
                os.expression = make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k);
                ord.orders.push_back(std::move(os));
            }
            return ExecuteSortOrTopNNodeOnTable(state, ord, std::move(tbl));
        };
        res_non_decomp = sort_by_keys(non_decomp_node, std::move(res_non_decomp));
        res_decomp = sort_by_keys(decomp_node, std::move(res_decomp));
    }

    std::vector<uint8_t> is_decomp_agg(num_aggs, 0u);
    std::vector<size_t> sub_slot(num_aggs, 0u);
    for (size_t i = 0u; i < decomp_idx.size(); ++i) {
        is_decomp_agg[decomp_idx[i]] = 1u;
        sub_slot[decomp_idx[i]] = num_keys + i;
    }
    for (size_t i = 0u; i < non_decomp_idx.size(); ++i) {
        sub_slot[non_decomp_idx[i]] = num_keys + i;
    }

    DeviceTable combined;
    combined.row_count = res_decomp.row_count;
    combined.device_id = state.device_id;
    combined.bindings = agg_node.output_bindings;
    combined.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) combined.columns.push_back(std::move(res_decomp.columns[k]));
    for (size_t a = 0u; a < num_aggs; ++a) {
        combined.columns.push_back(
            std::move((is_decomp_agg[a] != 0u ? res_decomp : res_non_decomp).columns[sub_slot[a]]));
    }
    out_table = std::move(combined);
    return true;
}

bool AggExprNeedsFlatVarcharMaterialization(const DeviceTable &input, const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return ExprRefsVarcharStoreRef(input, expr, true) &&
               (expr.return_type.id() == LogicalTypeId::VARCHAR ||
                ExprHasComputedVarcharTransform(expr, false));
    }
    const BoundAggregateExpression &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.filter && ExprRefsVarcharStoreRef(input, *agg.filter, true) &&
        ExprHasComputedVarcharTransform(*agg.filter, false)) {
        return true;
    }
    const std::string fname = CanonicalFuncName(agg);
    const bool is_count_only =
        (fname == "count" || fname == "count_star" || fname == "count_distinct");
    for (size_t c = 0u; c < agg.children.size(); ++c) {
        if (!agg.children[c] || !ExprRefsVarcharStoreRef(input, *agg.children[c], true)) continue;
        if (ExprHasComputedVarcharTransform(*agg.children[c], false) ||
            (!is_count_only && agg.children[c]->return_type.id() == LogicalTypeId::VARCHAR)) {
            return true;
        }
    }
    return false;
}

bool IsInsideChunkedVarcharAgg() { return t_chunked_agg_depth > 0; }

bool ShouldProactivelyChunkAggInput(const ExecNode &agg_node, const DeviceTable &input) {
    if (t_chunked_agg_depth > 0 || input.row_count <= kProactiveChunkThreshold) return false;
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] &&
            AggExprNeedsFlatVarcharMaterialization(input, *agg_node.expressions[a])) {
            return true;
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] && ExprHasComputedVarcharTransform(*agg_node.groups[k], false) &&
            ExprRefsVarcharStoreRef(input, *agg_node.groups[k], true)) {
            return true;
        }
    }
    return false;
}

bool TryExecuteChunkedVarcharAggWithLimitOpts(
    ExecRuntimeState &state, const ExecNode &agg_node,
    const std::vector<const ExecNode *> &proj_chain, const DeviceTable &base_table,
    const ops_detail::GroupedAggExecOptions *override_opts, DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0) return false;
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const bool has_limit = (override_opts != nullptr && override_opts->has_limit &&
                            stage_ctx.EffectiveTier() != ExecutionTier::Tier1Base);
    if (has_limit && override_opts->min_group_count > 1ULL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: chunked_varchar_agg: defer TopN-over-Agg fusion");
    }
    DeviceTable chunked_out;
    if (!TryExecuteChunkedVarcharAggregateOnBase(state, agg_node, proj_chain, base_table,
                                                 chunked_out)) {
        return false;
    }
    if (has_limit) {
        chunked_out = ops_detail::ApplyDeferredDictTopKOnGpu(
            state, std::move(chunked_out), agg_node, *override_opts, agg_node.groups.size(),
            agg_node.expressions.size());
    }
    out_table = std::move(chunked_out);
    return true;
}

bool TryExecuteChunkedVarcharTopNOnBase(ExecRuntimeState &state, const ExecNode &topn_node,
                                        const std::vector<const ExecNode *> &proj_chain,
                                        const DeviceTable &base_table, DeviceTable &out_table) {
    if (topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit || topn_node.limit_val < 0LL) {
        return false;
    }
    const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(topn_node.offset_val)
                             : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    if (lim == 0ULL) {
        out_table = fused_stage_op::MakeEmptyTableFromSchema(
            topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    const uint64_t keep_per_chunk =
        (lim <= std::numeric_limits<uint64_t>::max() - off) ? (lim + off) : lim;
    if (keep_per_chunk > 65536ULL) return false;

    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const ExecNode *bp = proj_chain.back();
        for (size_t i = 0u; i < bp->expressions.size(); ++i) {
            if (bp->expressions[i]) {
                fused_stage_op::CollectExprColRefs(base_table, *bp->expressions[i], used_cols);
            }
        }
    } else {
        std::fill(used_cols.begin(), used_cols.end(), 1u);
    }

    ExecNode chunk_topn = BuildChunkTopNNode(topn_node, keep_per_chunk);
    DeviceBuffer owned_active_ids;
    const int32_t *d_active_ids = nullptr;
    uint64_t active_rows = 0ULL;
    ExtractActiveIdsOnce(state, base_table, owned_active_ids, d_active_ids, active_rows);
    if (active_rows == 0ULL) {
        out_table = fused_stage_op::MakeEmptyTableFromSchema(
            topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }

    const DirectBottomProjPlan direct_plan =
        PrepareDirectBottomProjPlan(state, base_table, proj_chain, d_active_ids);
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    std::vector<DeviceTable> partials;
    fused_stage_op::StreamChunkedRowsWithOverflowRetry(
        stage_ctx, active_rows, kDefaultChunkRows, kMinChunkRows, 1ULL, "chunked_varchar_topn",
        [&](uint64_t pos, uint64_t &cur_n) {
            DeviceTable chunk = EvalProjectedChunkOnGpu(
                state, base_table, proj_chain, direct_plan, used_cols, d_active_ids, pos, cur_n);
            DeviceTable p_top = ExecuteSortOrTopNNodeOnTable(state, chunk_topn, std::move(chunk));
            if (p_top.row_count > 0ULL) partials.push_back(std::move(p_top));
        });

    if (partials.empty()) {
        out_table = fused_stage_op::MakeEmptyTableFromSchema(
            topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable cat = ConcatDeviceTablesOnGpu(state, partials, topn_node.output_types,
                                              topn_node.output_bindings);
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(cat));
    return true;
}

// ============================================================================
// Single-Pass E3 VM Helpers (Zero Constant-Column Allocation)
// ============================================================================

DeviceColumn EvalFusedScaleDecimalF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src_f64,
                                           uint8_t scale) {
    if (scale == 0u || src_f64.row_count == 0ULL) return ShareColumn(src_f64);
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_F64);
    b.Col(0u, 0u, TENZZA_DTYPE_F64);
    b.ConstF64(1u, std::pow(10.0, static_cast<double>(scale)));
    b.Emit(TENZZA_EOP_DIVIDE, 2u, 0u, 1u, 0u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins(1u, &src_f64);
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::DOUBLE);
}

DeviceColumn EvalFusedDateTruncDayToTsOnGpu(ExecRuntimeState &state, const DeviceColumn &child,
                                            const LogicalType &out_type) {
    uint64_t cast_meta = 0u;
    if (!PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, cast_meta)) {
        return CastColumnOnGpu(state, child, out_type);
    }
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I64);
    b.Col(0u, 0u, static_cast<uint8_t>(child.dtype));
    b.Emit(TENZZA_EOP_DATE_TRUNC_DAY, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I32, 0u,
           static_cast<uint8_t>(child.dtype));
    b.Emit(TENZZA_EOP_CAST, 2u, 1u, 0u, 0u, TENZZA_DTYPE_I64,
           static_cast<uint8_t>(expr_cast::kLogicalCast | TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW),
           0u, 0LL, cast_meta);
    std::vector<const DeviceColumn *> ins(1u, &child);
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_type);
}

DeviceColumn EvalFusedDateIntervalOnGpu(ExecRuntimeState &state, const DeviceColumn &tcol,
                                        const interval_t &iv, bool is_add,
                                        const LogicalType &out_type) {
    const TenzzaDType out_tdt =
        (out_type.id() == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const TenzzaExprOp aop = is_add ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;
    const int64_t eff_months =
        is_add ? static_cast<int64_t>(iv.months) : -static_cast<int64_t>(iv.months);

    fused_stage_op::ExprProgBuilder b(1u, out_tdt);
    uint8_t cur_reg = b.Col(0u, 0u, static_cast<uint8_t>(tcol.dtype));
    if (eff_months != 0LL) {
        cur_reg = b.Emit(TENZZA_EOP_ADD_MONTHS_INTERVAL, 1u, cur_reg, 0xFFu, 0u,
                         static_cast<uint8_t>(out_tdt), TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW,
                         0u, eff_months);
    } else if (tcol.dtype != out_tdt) {
        uint64_t cast_meta = 0u;
        if (PlanGpuCast(tcol.logical_type, out_type, cast_meta)) {
            cur_reg = b.Emit(TENZZA_EOP_CAST, 1u, cur_reg, 0u, 0u, static_cast<uint8_t>(out_tdt),
                             static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                                                  (cast_meta ? expr_cast::kLogicalCast : 0u)),
                             0u, 0LL, cast_meta);
        }
    }

    const bool has_day_or_us =
        (out_tdt == TENZZA_DTYPE_I32) ? (iv.days != 0) : (iv.days != 0 || iv.micros != 0LL);
    if (has_day_or_us) {
        bool host_delta_overflow = false;
        int64_t delta_val = 0LL;
        if (out_tdt == TENZZA_DTYPE_I32) {
            delta_val = static_cast<int64_t>(iv.days);
        } else {
            const int64_t max_d = std::numeric_limits<int64_t>::max() / Interval::MICROS_PER_DAY;
            const int64_t min_d = std::numeric_limits<int64_t>::min() / Interval::MICROS_PER_DAY;
            const int64_t iv_d = static_cast<int64_t>(iv.days);
            if (iv_d > max_d || iv_d < min_d) {
                host_delta_overflow = true;
            } else {
                const int64_t day_us = iv_d * Interval::MICROS_PER_DAY;
                if ((iv.micros > 0LL && day_us > std::numeric_limits<int64_t>::max() - iv.micros) ||
                    (iv.micros < 0LL && day_us < std::numeric_limits<int64_t>::min() - iv.micros)) {
                    host_delta_overflow = true;
                } else {
                    delta_val = day_us + iv.micros;
                }
            }
        }
        if (host_delta_overflow || delta_val != 0LL) {
            const uint8_t dt = static_cast<uint8_t>(out_tdt);
            const int64_t k_pos_inf =
                (out_tdt == TENZZA_DTYPE_I32)
                    ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                    : std::numeric_limits<int64_t>::max();
            const uint8_t r_pinf = 2u, r_ninf = 3u, r_zero = 4u, r_b0 = 5u, r_b1 = 6u, r_b2 = 7u,
                          r_fin_b = 8u, r_one = 9u, r_t0 = 10u, r_t1 = 11u, r_t2 = 12u, r_sum = 13u,
                          r_out = 14u;
            b.ConstI64(r_pinf, dt, k_pos_inf);
            b.ConstI64(r_ninf, dt, -k_pos_inf);
            b.ConstI64(r_zero, dt, 0LL);
            b.Emit(TENZZA_EOP_EQUAL, r_b0, cur_reg, r_pinf, 0u, TENZZA_DTYPE_BOOL);
            b.Emit(TENZZA_EOP_LESS_THAN_OR_EQUAL, r_b1, cur_reg, r_ninf, 0u, TENZZA_DTYPE_BOOL);
            b.Emit(TENZZA_EOP_OR, r_b2, r_b0, r_b1, 0u, TENZZA_DTYPE_BOOL);
            b.Emit(TENZZA_EOP_NOT, r_fin_b, r_b2, 0u, 0u, TENZZA_DTYPE_BOOL);
            b.ConstI64(r_one, dt, 1LL);
            if (host_delta_overflow) {
                b.Emit(TENZZA_EOP_CASE_WHEN, r_t0, r_fin_b, r_pinf, r_zero, dt);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_t1, r_fin_b, r_one, r_zero, dt);
                b.Emit(TENZZA_EOP_ADD, r_sum, r_t0, r_t1, 0u, dt,
                       TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_out, r_fin_b, r_sum, cur_reg, dt);
            } else {
                b.ConstI64(r_t0, dt, delta_val);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_t1, r_fin_b, cur_reg, r_zero, dt);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_t2, r_fin_b, r_t0, r_zero, dt);
                b.Emit(static_cast<uint8_t>(aop), r_sum, r_t1, r_t2, 0u, dt,
                       TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                b.Emit(TENZZA_EOP_EQUAL, r_b0, r_sum, r_pinf, 0u, TENZZA_DTYPE_BOOL);
                b.Emit(TENZZA_EOP_LESS_THAN_OR_EQUAL, r_b1, r_sum, r_ninf, 0u, TENZZA_DTYPE_BOOL);
                b.ConstI64(r_t0, dt, -2LL);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_t1, r_b1, r_t0, r_zero, dt);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_t2, r_b0, r_one, r_t1, dt);
                b.Emit(TENZZA_EOP_ADD, r_t0, r_sum, r_t2, 0u, dt,
                       TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
                b.Emit(TENZZA_EOP_CASE_WHEN, r_out, r_fin_b, r_t0, cur_reg, dt);
            }
        }
    }

    if (b.prog.num_instructions == 1u) {
        DeviceColumn out = ShareColumn(tcol);
        out.logical_type = out_type;
        return out;
    }
    std::vector<const DeviceColumn *> ins(1u, &tcol);
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_type);
}

DeviceColumn EvalFusedSelectedBranchIndexOnGpu(ExecRuntimeState &state, const DeviceColumn &mask,
                                               const DeviceColumn &rank) {
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I32);
    b.Col(0u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(1u, 1u, TENZZA_DTYPE_I32);
    b.ConstI64(2u, TENZZA_DTYPE_I32, -1LL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> ins = {&mask, &rank};
    return RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::INTEGER);
}

bool TryExecutePartitionedChunkedTopNOverAgg(ExecRuntimeState &state, const ExecNode &topn_node,
                                             DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0 || topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL || (topn_node.has_offset && topn_node.offset_val < 0LL) ||
        topn_node.orders.empty() || topn_node.children.size() != 1u || !topn_node.children[0]) {
        return false;
    }
    const fused_stage_op::FusedStageExecContext stage_ctx(state);
    const bool is_tier1 = (stage_ctx.EffectiveTier() == ExecutionTier::Tier1Base);
    const bool tier2_bloom_topk_allowed = !is_tier1;
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(
            headroom, tier2_bloom_topk_allowed)) {
        return false;
    }

    std::vector<const ExecNode *> above_projs, below_projs;
    const ExecNode *cur = CollectLinearProjChain(topn_node.children[0].get(), above_projs);
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE || cur->groups.empty() ||
        cur->groups.size() > 32u || cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }
    const ExecNode &agg_node = *cur;
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) return false;

    const ExecNode *base_child = CollectLinearProjChain(agg_node.children[0].get(), below_projs);
    if (base_child == nullptr) return false;
    bool has_varchar_group_key = false;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] &&
            (agg_node.groups[k]->return_type.id() == LogicalTypeId::VARCHAR ||
             ExprRefsAnyVarcharCol(*agg_node.groups[k]))) {
            has_varchar_group_key = true;
            break;
        }
    }
    const bool tight_or_t1 =
        plan::MemoryBoundedPolicy::ShouldForceVarcharGroupKeyTopNPartition(
            headroom, tier2_bloom_topk_allowed);
    if (!IsAggregateEligibleForChunkedVarchar(agg_node, below_projs, false, is_tier1) &&
        !(tight_or_t1 && has_varchar_group_key)) {
        return false;
    }

    const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(topn_node.offset_val)
                             : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    if (lim == 0ULL) {
        out_table = fused_stage_op::MakeEmptyTableFromSchema(
            topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    if (lim > (1ULL << 20) || off > (1ULL << 20)) return false;

    DeviceTable base_table = ExecuteExecNode(state, *base_child);
    EnsureHostTableUploadedToGpu(state, base_table);
    if (base_table.row_count <= kProactiveChunkThreshold) return false;
    const uint64_t post_scan_headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(
            post_scan_headroom, tier2_bloom_topk_allowed)) {
        return false;
    }

    const uint32_t num_parts = plan::MemoryBoundedPolicy::ComputeTopNOverAggPartitions(
        post_scan_headroom, tier2_bloom_topk_allowed);
    ExecNode part_topn = BuildChunkTopNNode(topn_node, lim + off);

    ScopedDepthInc depth_guard(t_chunked_agg_depth);
    std::vector<DeviceTable> part_topks;
    part_topks.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::vector<ChunkAggSpecInfo> p_infos = infos;
        DeviceTable agg_part;
        if (!ExecutePureDecomposableChunkedAgg(state, agg_node, below_projs, base_table, p_infos,
                                               agg_part, num_parts, p)) {
            return false;
        }
        if (agg_part.row_count == 0ULL) continue;
        DeviceTable stage = std::move(agg_part);
        for (size_t ap = above_projs.size(); ap > 0u; --ap) {
            stage = ExecuteProjectionNodeWithInput(state, *above_projs[ap - 1u], std::move(stage));
        }
        DeviceTable ptop = ExecuteSortOrTopNNodeOnTable(state, part_topn, std::move(stage));
        if (ptop.row_count > 0ULL) part_topks.push_back(std::move(ptop));
    }

    if (part_topks.empty()) {
        out_table = fused_stage_op::MakeEmptyTableFromSchema(
            topn_node.output_types, topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, part_topks, topn_node.output_types,
                                                 topn_node.output_bindings);
    part_topks.clear();
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(merged));
    return true;
}

} // namespace tenzza
} // namespace duckdb
