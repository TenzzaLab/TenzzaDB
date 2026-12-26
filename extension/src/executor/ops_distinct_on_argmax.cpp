// SPDX-License-Identifier: Apache-2.0
// Single-Pass GPU ARG_MIN / ARG_MAX for Ordered DISTINCT ON (exact NULLS FIRST/LAST,
// tie-break safety, filter_bitmask zero-copy, and StoreScan late materialization).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_join_api.h"
#include "tenzza_types.h"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {
using namespace window_sort_setop_detail;
uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows, uint64_t estimated_ndv, bool has_limit, uint32_t num_keys, uint32_t num_aggs, bool all_fixed_keys_and_aggs, uint64_t bytes_per_group, uint64_t default_cap, uint64_t initial_floor);
namespace {
inline bool IsOrdDistKeyEligibleType(const LogicalType &t) { return t.id() != LogicalTypeId::INTERVAL && !t.IsNested(); }
inline bool IsOrdDistOrderEligibleType(const LogicalType &t) { TenzzaDType dt = TENZZA_DTYPE_I64; return t.id() == LogicalTypeId::SQLNULL || (IsOrdDistKeyEligibleType(t) && TryMapLogicalTypeToBridgeDType(t, dt) && dt <= TENZZA_DTYPE_VARCHAR); }
inline void PrepareAggWorkCol(ExecRuntimeState &state, DeviceColumn &col) {
    if (col.IsNativeNested()) col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
    else if (col.IsTransientDict()) col = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
    else if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) col = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
    else if (col.IsStoreRef() && (state.device_id != 0 || col.dtype == TENZZA_DTYPE_I128)) EnsureFlatOnGpu(col, state.device_id);
}
inline bool ExprsSemanticallyEqualOnChild(const Expression &a, const Expression &b, const ExecNode &ch) {
    if (a.return_type != b.return_type) return false;
    size_t sa = 0u, sb = 0u; const size_t nc = ch.output_bindings.size();
    return a.Equals(b) || (ast_analysis::ResolveExprColSlotAst(a, ch.output_bindings, nc, sa) &&
                           ast_analysis::ResolveExprColSlotAst(b, ch.output_bindings, nc, sb) && sa == sb);
}
inline DeviceBuffer BuildIsNullBitmaskOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceBuffer b = PackBoolColumnToBitmaskOnGpu(gpu_micro::EvalUnaryOp(state, col, TENZZA_EOP_IS_NULL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN), state.device_id);
    state.RecordKernelLaunch(1ULL); return b;
}
inline DeviceColumn CoalesceTwoI32ColsOnGpu(ExecRuntimeState &state, const DeviceColumn &a, const DeviceColumn &b) {
    DeviceColumn m = gpu_micro::EvalBinaryOp(state, a, b, TENZZA_EOP_COALESCE, TENZZA_DTYPE_I32, LogicalType::INTEGER);
    EnsureFlatOnGpu(m, state.device_id); return m;
}
inline uint64_t EffRowsFast(const DeviceTable &t) {
    return (t.has_filter_bitmask && t.has_filter_surviving_count && t.filter_surviving_count <= t.row_count) ? t.filter_surviving_count : t.row_count;
}

struct OrderedDistinctAnalysis {
    bool eligible; size_t non_key_count, non_key_order_idx[2]; bool is_desc[2], nulls_first[2];
    OrderedDistinctAnalysis() : eligible(false), non_key_count(0u) {
        non_key_order_idx[0] = non_key_order_idx[1] = 0u; is_desc[0] = is_desc[1] = nulls_first[0] = nulls_first[1] = false;
    }
};

bool AnalyzeOrderedDistinctNode(ExecRuntimeState &state, const ExecNode &node, OrderedDistinctAnalysis &out) {
    out = OrderedDistinctAnalysis();
    if (!state.forced_variant.empty() || node.orders.empty() ||
        node.expressions.empty() || node.expressions.size() > TENZZA_AGG_MAX_KEYS ||
        node.children.size() != 1u || !node.children[0] || !GetNativeAnalyticalApi().HasGroupedAggExt()) return false;
    const ExecNode &ch = *node.children[0];
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        if (!node.expressions[k]) return false;
        CheckNonBinaryCollationOrThrow(*node.expressions[k]);
        if (node.expressions[k]->IsVolatile() || node.expressions[k]->HasSubquery() || !IsOrdDistKeyEligibleType(node.expressions[k]->return_type)) return false;
    }
    size_t nk = 0u, nki[2] = {0u, 0u};
    for (size_t o = 0u; o < node.orders.size(); ++o) {
        if (!node.orders[o].expression) return false;
        const Expression &oe = *node.orders[o].expression; CheckNonBinaryCollationOrThrow(oe);
        if (oe.IsVolatile() || oe.HasSubquery()) return false;
        bool cov = false;
        for (size_t k = 0u; !cov && k < node.expressions.size(); ++k) cov = ExprsSemanticallyEqualOnChild(oe, *node.expressions[k], ch);
        for (size_t p = 0u; !cov && p < nk; ++p) cov = ExprsSemanticallyEqualOnChild(oe, *node.orders[nki[p]].expression, ch);
        if (!cov) { if (nk >= 2u) return false; nki[nk++] = o; }
    }
    const auto &opts = DBConfig::GetConfig(state.exec_ctx.client).options;
    for (size_t i = 0u; i < nk; ++i) {
        const ExecOrderSpec &ord = node.orders[nki[i]];
        if (!IsOrdDistOrderEligibleType(ord.expression->return_type)) return false;
        out.non_key_order_idx[i] = nki[i];
        const bool d = (((ord.type == OrderType::ORDER_DEFAULT) ? opts.default_order_type : ord.type) == OrderType::DESCENDING);
        out.is_desc[i] = d;
        out.nulls_first[i] = (ord.null_order == OrderByNullType::NULLS_FIRST || ord.null_order == OrderByNullType::NULLS_LAST)
            ? (ord.null_order == OrderByNullType::NULLS_FIRST)
            : (opts.default_null_order == DefaultOrderByNullType::NULLS_FIRST ? true
               : (opts.default_null_order == DefaultOrderByNullType::NULLS_LAST ? false
                  : (opts.default_null_order == DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC ? !d : d)));
    }
    out.non_key_count = nk; out.eligible = true; return true;
}

bool SelectOrderedDistinctWinRowIds(ExecRuntimeState &state, DeviceTable &wtbl, size_t nkeys, bool has_ord, size_t oidx,
                                    bool is_desc, bool nf, uint64_t ndv, DeviceBuffer &d_win, uint64_t &og) {
    og = 0ULL; d_win.Reset(); if (!wtbl.row_count) return true;
    const size_t tot = has_ord ? (oidx + 1u) : nkeys;
    if (wtbl.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || !nkeys || nkeys > TENZZA_AGG_MAX_KEYS || tot > wtbl.columns.size()) return false;
    const uint64_t eff = EffRowsFast(wtbl); if (!eff) return true;
    for (size_t c = 0u; c < tot; ++c) PrepareAggWorkCol(state, wtbl.columns[c]);
    std::vector<TenzzaAggKeySpec> ksp(nkeys); for (size_t k = 0u; k < nkeys; ++k) { ksp[k] = TenzzaAggKeySpec{}; ksp[k].col_idx = static_cast<uint32_t>(k); }
    if (!has_ord || wtbl.columns[oidx].logical_type.id() == LogicalTypeId::SQLNULL) {
        std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
        DeviceBuffer dr; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
        RunGroupedAggWithRetry(state, wtbl, ksp, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false, nullptr, dr, ok, oa, rd);
        if ((og = rd.out_num_groups) > 0ULL) d_win = std::move(dr); return true;
    }
    const DeviceColumn &ocol = wtbl.columns[oidx]; DeviceBuffer vnull; bool need_nf = false;
    if (nf && (!ocol.IsFlat() || ocol.has_nulls)) {
        vnull = BuildIsNullBitmaskOnGpu(state, ocol); uint64_t nc = 0ULL;
        if (!TryCountBitmaskSetBitsOnGpu(state, vnull, wtbl.row_count, nc) || nc > 0ULL) need_nf = true; else vnull.Reset();
    }
    const uint32_t ri = static_cast<uint32_t>(wtbl.columns.size()); wtbl.columns.push_back(gpu_micro::MakeArangeI32(state, wtbl.row_count));
    const bool need_rep = !need_nf && !nf; const size_t na = need_nf ? 2u : 1u, ai = need_nf ? 1u : 0u;
    std::vector<TenzzaAggSpec> as(na); std::vector<TenzzaAggExtSpec> es(na);
    std::memset(&as[0], 0, na * sizeof(TenzzaAggSpec)); std::memset(&es[0], 0, na * sizeof(TenzzaAggExtSpec));
    if (need_nf) { as[0].agg_op = TENZZA_AGG_OP_MIN; as[0].value_col_idx = ri; as[0].has_filter_mask = 1u; as[0].d_filter_bitmask_or_null = vnull.As<uint64_t>(); }
    as[ai].agg_op = static_cast<int32_t>(is_desc ? TENZZA_AGG_OP_ARG_MAX : TENZZA_AGG_OP_ARG_MIN); as[ai].value_col_idx = ri; es[ai].order_col_idx = static_cast<uint32_t>(oidx);
    std::vector<TenzzaColumnView> wv; for (size_t c = 0u; c < wtbl.columns.size(); ++c) wv.push_back(wtbl.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc wd{}; wd.num_cols = static_cast<uint32_t>(wv.size()); wd.row_count = wtbl.row_count; wd.cols = &wv[0];
    TenzzaAggPlanDesc plan{}; plan.variant_hint = TENZZA_AGG_VARIANT_AUTO; plan.num_keys = static_cast<uint32_t>(nkeys); plan.num_aggs = static_cast<uint32_t>(na);
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); plan.keys = &ksp[0]; plan.aggs = &as[0];
    plan.d_global_filter_bitmask_or_null = wtbl.has_filter_bitmask ? wtbl.filter_bitmask.As<uint64_t>() : nullptr;
    uint64_t cap = ComputeSafeHighCardGroupCap(state.device_id, eff, ndv, false, static_cast<uint32_t>(nkeys), static_cast<uint32_t>(na), false,
                                               static_cast<uint64_t>(na) * 5ULL + (need_rep ? 4ULL : 0ULL), std::min<uint64_t>(eff, 1048576ULL), 64ULL);
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    DeviceBuffer d_rep; std::vector<DeviceColumn> oa; TenzzaAggResultDesc rd{}; bool ok = false;
    for (int att = 0; att < 20; ++att) {
        plan.ndv_hint = (att > 0) ? cap : ((ndv > 0ULL) ? std::min<uint64_t>(eff, ndv) : 0ULL);
        if (need_rep) d_rep.Allocate(cap * sizeof(uint32_t), state.device_id); else d_rep.Reset();
        oa.clear(); std::vector<TenzzaColumnView> av(na);
        for (size_t a = 0u; a < na; ++a) { oa.push_back(AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cap, 0ULL, true, state.device_id)); av[a] = oa[a].MakeMutableView(); }
        rd = TenzzaAggResultDesc{}; rd.capacity_groups = cap; rd.d_rep_row_ids_out = need_rep ? d_rep.As<uint32_t>() : nullptr; rd.out_agg_cols = &av[0];
        const int32_t rc = api.agg_eval_ext(&wd, &plan, &es[0], &rd, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) { const uint64_t nxt = (rd.out_num_groups > cap) ? rd.out_num_groups : std::min<uint64_t>(eff, std::max<uint64_t>(cap * 2ULL, 64ULL)); if (nxt <= cap) return false; cap = nxt; continue; }
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc == TENZZA_AGG_ERR_NON_BINARY_COLLATION) ThrowOnAggStatus(rc);
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED || rc == TENZZA_AGG_ERR_DEVICE_ALLOC || rc == TENZZA_AGG_ERR_OVERFLOW) return false;
        ThrowOnAggStatus(rc);
        for (size_t a = 0u; a < na; ++a) { oa[a].row_count = rd.out_num_groups; oa[a].byte_count = av[a].byte_count; oa[a].has_nulls = (av[a].has_nulls != 0u); }
        ok = true; break;
    }
    if (!ok) return false;
    state.RecordVariant("agg.a4_global_hash", "distinct_on_arg_minmax"); state.RecordKernelLaunch(1ULL);
    if ((og = rd.out_num_groups) == 0ULL) return true;
    d_win = need_nf ? std::move(CoalesceTwoI32ColsOnGpu(state, oa[0], oa[1]).data)
                    : ((need_rep && oa[0].has_nulls) ? std::move(CoalesceTwoI32ColsOnGpu(state, oa[0], gpu_micro::WrapI32Buf(d_rep.Share(), og, state.device_id)).data) : std::move(oa[0].data));
    return true;
}

bool TryPackTwoOrderColsToU64OnGpu(ExecRuntimeState &state, const DeviceColumn &v0, const DeviceColumn &v1,
                                   const bool desc[2], const bool nf[2], DeviceColumn &out) {
    auto info = [](TenzzaDType dt, uint32_t &b, bool &s, int64_t &bi) -> bool {
        b = (dt == TENZZA_DTYPE_BOOL) ? 1u : ((dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_U8) ? 8u : ((dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_U16) ? 16u : ((dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32) ? 32u : 0u)));
        s = (dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32); bi = s ? (1LL << (b - 1u)) : 0LL; return b != 0u;
    };
    uint32_t w0 = 0u, w1 = 0u; bool s0 = false, s1 = false; int64_t b0 = 0LL, b1 = 0LL;
    if (!info(v0.dtype, w0, s0, b0) || !info(v1.dtype, w1, s1, b1) || w0 + w1 > 64u) return false;
    bool nn0 = (!v0.IsFlat() || v0.has_nulls), nn1 = (!v1.IsFlat() || v1.has_nulls); uint64_t nc = 0ULL;
    if (w0 + (nn0 ? 1u : 0u) + w1 + (nn1 ? 1u : 0u) > 64u) {
        if (nn0 && TryCountBitmaskSetBitsOnGpu(state, BuildIsNullBitmaskOnGpu(state, v0), v0.row_count, nc) && nc == 0ULL) nn0 = false;
        if (nn1 && (w0 + (nn0 ? 1u : 0u) + w1 + 1u > 64u) && TryCountBitmaskSetBitsOnGpu(state, BuildIsNullBitmaskOnGpu(state, v1), v1.row_count, nc) && nc == 0ULL) nn1 = false;
        if (w0 + (nn0 ? 1u : 0u) + w1 + (nn1 ? 1u : 0u) > 64u) return false;
    }
    gpu_micro::GpuProg p;
    auto enc = [&](const DeviceColumn &vc, uint32_t w, bool sig, int64_t bias, bool d, bool n_f, bool nn) -> uint8_t {
        uint8_t r = p.In(vc);
        r = sig ? p.Cast(p.Bin(TENZZA_EOP_ADD, p.Cast(r, TENZZA_DTYPE_I64), p.I64(bias), TENZZA_DTYPE_I64), TENZZA_DTYPE_U64) : p.Cast(r, TENZZA_DTYPE_U64);
        if (d) r = p.Bin(TENZZA_EOP_BIT_XOR, r, p.U64((w == 64u) ? ~0ULL : ((1ULL << w) - 1ULL)), TENZZA_DTYPE_U64);
        if (nn) r = n_f ? p.Bin(TENZZA_EOP_COALESCE, p.Bin(TENZZA_EOP_BIT_OR, r, p.U64(1ULL << w), TENZZA_DTYPE_U64), p.U64(0ULL), TENZZA_DTYPE_U64)
                        : p.Bin(TENZZA_EOP_COALESCE, r, p.U64(1ULL << w), TENZZA_DTYPE_U64);
        return r;
    };
    const uint8_t r0 = enc(v0, w0, s0, b0, desc[0], nf[0], nn0), r1 = enc(v1, w1, s1, b1, desc[1], nf[1], nn1);
    out = p.Run(state, p.Bin(TENZZA_EOP_BIT_OR, p.Bin(TENZZA_EOP_BIT_SHL, r0, p.U64(w1 + (nn1 ? 1u : 0u)), TENZZA_DTYPE_U64), r1, TENZZA_DTYPE_U64), TENZZA_DTYPE_U64, LogicalType::UBIGINT);
    EnsureFlatOnGpu(out, state.device_id); return true;
}

bool SelectTwoKeyTieBreakWinRowIds(ExecRuntimeState &state, DeviceTable &wtbl, size_t nkeys, const bool desc[2],
                                   const bool nf[2], uint64_t ndv, DeviceBuffer &d_win, uint64_t &og) {
    og = 0ULL; d_win.Reset(); if (!wtbl.row_count) return true;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (wtbl.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || !api.HasHashJoin() ||
        !nkeys || nkeys > TENZZA_AGG_MAX_KEYS || nkeys + 1u > TENZZA_JOIN_MAX_KEYS || nkeys + 2u > wtbl.columns.size()) return false;
    if (!EffRowsFast(wtbl)) return true;
    for (size_t c = 0u; c < nkeys + 2u; ++c) { if (c < nkeys && wtbl.columns[c].logical_type.id() == LogicalTypeId::SQLNULL) return false; PrepareAggWorkCol(state, wtbl.columns[c]); }
    const DeviceColumn &v0 = wtbl.columns[nkeys]; const bool tnf0 = nf[0] && (!v0.IsFlat() || v0.has_nulls);
    std::vector<TenzzaAggKeySpec> p1k(nkeys); for (size_t k = 0u; k < nkeys; ++k) { p1k[k] = TenzzaAggKeySpec{}; p1k[k].col_idx = static_cast<uint32_t>(k); }
    std::vector<TenzzaAggSpec> p1a(1u); std::memset(&p1a[0], 0, sizeof(TenzzaAggSpec));
    p1a[0].agg_op = static_cast<int32_t>(desc[0] ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN); p1a[0].value_col_idx = static_cast<uint32_t>(nkeys);
    std::vector<LogicalType> p1t(1u, v0.logical_type); std::vector<TenzzaDType> p1d(1u, v0.dtype); std::vector<uint64_t> p1v(1u, v0.dtype == TENZZA_DTYPE_VARCHAR ? 4096ULL : 0ULL);
    if (tnf0) {
        TenzzaAggSpec cs{}, cv{}; cs.agg_op = TENZZA_AGG_OP_COUNT_STAR; cv.agg_op = TENZZA_AGG_OP_COUNT; cv.value_col_idx = static_cast<uint32_t>(nkeys);
        p1a.push_back(cs); p1a.push_back(cv); p1t.insert(p1t.end(), 2u, LogicalType::BIGINT); p1d.insert(p1d.end(), 2u, TENZZA_DTYPE_I64); p1v.insert(p1v.end(), 2u, 0ULL);
    }
    GroupedAggExecOptions gopts; gopts.estimated_ndv = ndv; DeviceBuffer d_rep; std::vector<DeviceColumn> p1ok, p1oa; TenzzaAggResultDesc p1r{};
    RunGroupedAggWithRetry(state, wtbl, p1k, p1a, p1t, p1d, p1v, TENZZA_AGG_VARIANT_AUTO, true, &gopts, d_rep, p1ok, p1oa, p1r);
    const uint64_t gcnt = p1r.out_num_groups; if (!gcnt) return true;
    DeviceColumn v0w = std::move(p1oa[0]);
    if (tnf0) {
        DeviceBuffer dnn = PackBoolColumnToBitmaskOnGpu(gpu_micro::EvalCmpOp(state, p1oa[1], p1oa[2], TENZZA_EOP_EQUAL), state.device_id); state.RecordKernelLaunch(1ULL);
        uint64_t nng = 0ULL;
        if (!TryCountBitmaskSetBitsOnGpu(state, dnn, gcnt, nng) || nng < gcnt) {
            EnsureFlatOnGpu(v0w, state.device_id);
            v0w.valid_bits = (v0w.has_nulls && !v0w.valid_bits.Empty()) ? IntersectBitmasksOnGpu(v0w.valid_bits, dnn, gcnt, state.device_id) : std::move(dnn);
            v0w.has_nulls = true;
        }
    }
    const uint32_t jnk = static_cast<uint32_t>(nkeys + 1u);
    std::vector<DeviceColumn> bc, pc; for (size_t k = 0u; k < nkeys; ++k) { bc.push_back(std::move(p1ok[k])); pc.push_back(ShareColumn(wtbl.columns[k])); }
    bc.push_back(std::move(v0w)); pc.push_back(ShareColumn(wtbl.columns[nkeys]));
    std::vector<TenzzaColumnView> bv(jnk), pv(jnk); std::vector<TenzzaJoinKeySpec> jk(jnk);
    for (uint32_t c = 0u; c < jnk; ++c) {
        if (bc[c].dtype != pc[c].dtype) return false;
        if (JoinNeedsFlatKey(bc[c], state.device_id, false)) EnsureFlatOnGpu(bc[c], state.device_id);
        if (JoinNeedsFlatKey(pc[c], state.device_id, false)) EnsureFlatOnGpu(pc[c], state.device_id);
        bv[c] = bc[c].MakeViewAllowIndexed(); pv[c] = pc[c].MakeViewAllowIndexed();
        jk[c] = TenzzaJoinKeySpec{}; jk[c].build_col_idx = jk[c].probe_col_idx = c; jk[c].is_not_distinct_from = 1u; jk[c].cmp_op = TENZZA_JOIN_CMP_EQ;
    }
    TenzzaTableDesc bd{}, pd{}; bd.num_cols = pd.num_cols = jnk; bd.row_count = gcnt; bd.cols = &bv[0]; pd.row_count = wtbl.row_count; pd.cols = &pv[0];
    DeviceBuffer dtie = wtbl.has_filter_bitmask ? IntersectBitmasksOnGpu(wtbl.filter_bitmask, wtbl.filter_bitmask, wtbl.row_count, state.device_id)
                                                : DeviceBuffer(BitmaskWordCount(wtbl.row_count) * sizeof(uint64_t), state.device_id);
    TenzzaJoinPlanDesc jp{}; jp.join_kind = TENZZA_JOIN_SEMI; jp.variant_hint = TENZZA_JOIN_VARIANT_AUTO; jp.num_keys = jnk;
    jp.is_not_distinct_from_mask = (jnk < 32u) ? ((1u << jnk) - 1u) : ~0u; jp.keys = &jk[0];
    jp.plan_flags = TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT | (wtbl.has_filter_bitmask ? TENZZA_JOIN_PLAN_FLAG_PROBE_FILTER_MASK : 0u);
    TenzzaJoinResultDesc jr{}; jr.d_mark_valid_bits_out = dtie.As<uint64_t>();
    const int32_t jrc = api.join_core_eval(&bd, &pd, &jp, &jr, state.device_id);
    if (jrc == TENZZA_ERR_CANCELLED) throw InterruptException();
    if (jrc != TENZZA_JOIN_OK) return false;
    RecordExecutedJoinVariant(state, jr.executed_variant); state.RecordKernelLaunch(1ULL);
    const uint64_t tcnt = jr.out_match_count; if (!tcnt) return true;
    if (tcnt == gcnt || tcnt * 8ULL < wtbl.row_count) {
        DeviceBuffer trids(tcnt * sizeof(uint32_t), state.device_id); uint64_t sn = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, dtie.As<uint64_t>(), wtbl.row_count, trids.As<uint32_t>(), &sn, state.device_id), "SelectTwoKeyTieBreakWinRowIds:select_ties");
        state.RecordKernelLaunch(1ULL);
        if (tcnt == gcnt) { d_win = std::move(trids); og = sn; return true; }
        if (!sn) return true;
        DeviceTable tw; tw.row_count = sn; tw.device_id = state.device_id;
        for (size_t k = 0u; k < nkeys; ++k) tw.columns.push_back(GatherColumn(wtbl.columns[k], trids.As<int32_t>(), sn, false, state.device_id));
        tw.columns.push_back(GatherColumn(wtbl.columns[nkeys + 1u], trids.As<int32_t>(), sn, false, state.device_id));
        DeviceBuffer dl; if (!SelectOrderedDistinctWinRowIds(state, tw, nkeys, true, nkeys, desc[1], nf[1], gcnt, dl, og)) return false;
        if (og > 0ULL) MapLocalRowIdsThroughSelection(state, trids, sn, dl, og, d_win, "SelectTwoKeyTieBreakWinRowIds:map_local_win_rids");
        return true;
    }
    DeviceTable p2; p2.row_count = wtbl.row_count; p2.device_id = state.device_id;
    p2.has_filter_bitmask = true; p2.filter_bitmask = std::move(dtie); p2.has_filter_surviving_count = true; p2.filter_surviving_count = tcnt;
    for (size_t k = 0u; k < nkeys; ++k) p2.columns.push_back(ShareColumn(wtbl.columns[k]));
    p2.columns.push_back(ShareColumn(wtbl.columns[nkeys + 1u]));
    return SelectOrderedDistinctWinRowIds(state, p2, nkeys, true, nkeys, desc[1], nf[1], gcnt, d_win, og);
}

bool SelectOrderedDistinctWinRowIdsMulti(ExecRuntimeState &state, DeviceTable &wtbl, size_t nkeys, size_t nords,
                                         const bool desc[2], const bool nf[2], uint64_t ndv, DeviceBuffer &d_win, uint64_t &og) {
    if (nords <= 1u) return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, nords == 1u, nkeys, nords ? desc[0] : false, nords ? nf[0] : false, ndv, d_win, og);
    if (nords != 2u || nkeys + 2u > wtbl.columns.size()) return false;
    const bool n0 = (wtbl.columns[nkeys].logical_type.id() == LogicalTypeId::SQLNULL), n1 = (wtbl.columns[nkeys + 1u].logical_type.id() == LogicalTypeId::SQLNULL);
    if (n0 && n1) return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, false, nkeys, false, false, ndv, d_win, og);
    if (n0 || n1) { if (n0) wtbl.columns[nkeys] = std::move(wtbl.columns[nkeys + 1u]); wtbl.columns.pop_back(); return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, true, nkeys, n0 ? desc[1] : desc[0], n0 ? nf[1] : nf[0], ndv, d_win, og); }
    DeviceColumn pk;
    if (TryPackTwoOrderColsToU64OnGpu(state, wtbl.columns[nkeys], wtbl.columns[nkeys + 1u], desc, nf, pk)) {
        DeviceTable pw; pw.row_count = wtbl.row_count; pw.device_id = state.device_id; ShareFilterBitmaskMeta(wtbl, pw);
        for (size_t k = 0u; k < nkeys; ++k) pw.columns.push_back(ShareColumn(wtbl.columns[k])); pw.columns.push_back(std::move(pk));
        return SelectOrderedDistinctWinRowIds(state, pw, nkeys, true, nkeys, false, false, ndv, d_win, og);
    }
    return SelectTwoKeyTieBreakWinRowIds(state, wtbl, nkeys, desc, nf, ndv, d_win, og);
}

template <typename CompactFn>
bool EvalOrdDistWorkWithRetry(ExecRuntimeState &state, DeviceTable &base, const std::vector<const Expression *> &kexprs,
                              const std::vector<const Expression *> &oexprs, bool has_lazy, CompactFn compact_fn, DeviceTable &work_out, bool &empty_out) {
    empty_out = false;
    for (int pass = 0; pass < 2; ++pass) {
        try {
            work_out = DeviceTable(); work_out.row_count = base.row_count; work_out.device_id = state.device_id; ShareFilterBitmaskMeta(base, work_out);
            for (size_t k = 0u; k < kexprs.size(); ++k) work_out.columns.push_back(EvaluateExprOnGpu(state, base, *kexprs[k], ExprLoweringSite::GROUP_BY_KEY));
            for (size_t o = 0u; o < oexprs.size(); ++o) work_out.columns.push_back(EvaluateExprOnGpu(state, base, *oexprs[o], ExprLoweringSite::AGG_INPUT));
            return true;
        } catch (const OutOfRangeException &) { if (pass == 0 && has_lazy) { if (!compact_fn(empty_out)) return false; if (empty_out) return true; continue; } throw; }
          catch (const ConversionException &) { if (pass == 0 && has_lazy) { if (!compact_fn(empty_out)) return false; if (empty_out) return true; continue; } throw; }
    }
    return false;
}

} // namespace

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteOrderedDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    OrderedDistinctAnalysis an; StoreScanProjFilterStack stack;
    if (!AnalyzeOrderedDistinctNode(state, node, an) || !PeelStoreScanProjFilterStack(state, node.children[0].get(), true, stack) ||
        stack.src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<const Expression *> top_e, kp;
    for (size_t k = 0u; k < node.expressions.size(); ++k) { top_e.push_back(node.expressions[k].get()); kp.push_back(node.expressions[k].get()); }
    for (size_t o = 0u; o < an.non_key_count; ++o) top_e.push_back(node.orders[an.non_key_order_idx[o]].expression.get());
    if (!ValidateMidProjsStrict(stack, top_e)) return false;

    std::unordered_set<uint64_t> nbinds; std::unordered_set<idx_t> nrefs; bool bad = false;
    vector<unique_ptr<Expression>> ikeys; std::vector<const Expression *> ikp, iop;
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        unique_ptr<Expression> cp;
        if (!InlineNormalizeStoreExpr(stack, *node.expressions[k], 256u, cp) || ExprContainsErrorFunction(*cp) || !IsOrdDistKeyEligibleType(cp->return_type) ||
            !ast_analysis::CollectExprRefsAst(*cp, nbinds, nrefs, bad) || bad || !nrefs.empty()) return false;
        ikp.push_back(cp.get()); ikeys.push_back(std::move(cp));
    }
    unique_ptr<Expression> iords[2]; bool ed[2] = {false, false}, enf[2] = {false, false}; size_t eoc = 0u;
    for (size_t o = 0u; o < an.non_key_count; ++o) {
        unique_ptr<Expression> co;
        if (!InlineNormalizeStoreExpr(stack, *node.orders[an.non_key_order_idx[o]].expression, 256u, co) || ExprContainsErrorFunction(*co) || !IsOrdDistOrderEligibleType(co->return_type)) return false;
        bool red = false;
        for (size_t k = 0u; !red && k < ikeys.size(); ++k) red = (co->return_type == ikeys[k]->return_type && co->Equals(*ikeys[k]));
        for (size_t p = 0u; !red && p < eoc; ++p) red = (co->return_type == iords[p]->return_type && co->Equals(*iords[p]));
        if (!red) {
            if (!ast_analysis::CollectExprRefsAst(*co, nbinds, nrefs, bad) || bad || !nrefs.empty()) return false;
            iop.push_back(co.get()); iords[eoc] = std::move(co); ed[eoc] = an.is_desc[o]; enf[eoc] = an.nulls_first[o]; ++eoc;
        }
    }
    std::vector<StoreColSpec> ws; vector<ColumnBinding> wb;
    for (auto it = nbinds.begin(); it != nbinds.end(); ++it) { auto bi = stack.base_bind_to_slot.find(*it); if (bi == stack.base_bind_to_slot.end()) return false; ws.push_back(stack.base_specs[bi->second]); wb.push_back(stack.base_bindings[bi->second]); }
    StoreScanFilterState fs;
    if (!EvalStoreScanFilterToLazyMaskOrIds(state, stack, fs)) return false;
    if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable wbase, wtbl; bool emp = false;
    if (!MaterializeStoreWorkBase(state, stack, fs, ws, wb, false, "TryExecuteOrderedDistinctOnOverStoreScan:compact_mask", wbase) ||
        !EvalOrdDistWorkWithRetry(state, wbase, ikp, iop, fs.use_lazy_filter_mask, [&](bool &eo) { if (!MaterializeStoreWorkBase(state, stack, fs, ws, wb, true, "TryExecuteOrderedDistinctOnOverStoreScan:compact_mask", wbase)) return false; eo = fs.empty_result; return true; }, wtbl, emp)) return false;
    if (emp) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    const uint64_t ndv = EstimateKeyExprsNdv(state, node.children[0].get(), kp, fs.eff_rows, node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL);
    DeviceBuffer d_win, d_base; uint64_t og = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, wtbl, ikeys.size(), eoc, ed, enf, ndv, d_win, og)) return false;
    if (!og) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    const int32_t *rp = d_win.As<int32_t>(); const DeviceBuffer *rb = &d_win;
    if (fs.has_sel && !fs.use_lazy_filter_mask) { MapLocalRowIdsThroughSelection(state, fs.d_surv_ids, fs.surviving, d_win, og, d_base, "TryExecuteOrderedDistinctOnOverStoreScan:map_win_rids"); rp = d_base.As<int32_t>(); rb = &d_base; }
    return LateMaterializeStoreRowsAndReplayProjs(state, stack, fs, rp, rb, og, node.output_types, node.output_bindings, "TryExecuteOrderedDistinctOnOverStoreScan:host_direct_d2h", out_table);
}

// Outer `(TOP_N | LIMIT) -> [0..2 PROJECTION] -> DISTINCT(!orders.empty()) -> StoreScan`:
// computes winning base row IDs via ARG_MIN/ARG_MAX, applies outer LIMIT/TOP_N on sort keys
// ONLY, and late-materializes wide payload columns (URL, Title) ONLY for the final <= K rows.
bool TryExecuteTopNOrLimitOverOrderedDistinctOn(ExecRuntimeState &state, const ExecNode &top_node, DeviceTable &out_table) {
    const bool is_topn = (top_node.kind == ExecNodeKind::TOP_N), is_limit = (top_node.kind == ExecNodeKind::LIMIT);
    if ((!is_topn && !is_limit) || !top_node.has_limit || top_node.limit_val < 0LL ||
        (top_node.has_offset && top_node.offset_val < 0LL) ||
        (is_topn && (top_node.orders.empty() || top_node.orders.size() > TENZZA_SORT_MAX_KEYS)) ||
        !state.forced_variant.empty() || top_node.children.size() != 1u || !top_node.children[0]) return false;
    const uint64_t lim = static_cast<uint64_t>(top_node.limit_val);
    const uint64_t off = (top_node.has_offset && top_node.offset_val > 0LL) ? static_cast<uint64_t>(top_node.offset_val) : 0ULL;

    std::vector<const ExecNode *> outer_projs;
    const ExecNode *cur = top_node.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && outer_projs.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i] || !ast_analysis::IsNonThrowingExpr(*cur->expressions[i])) return false;
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
        }
        outer_projs.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::DISTINCT) return false;
    const ExecNode &dnode = *cur;
    OrderedDistinctAnalysis an; StoreScanProjFilterStack stack;
    if (!AnalyzeOrderedDistinctNode(state, dnode, an) || !PeelStoreScanProjFilterStack(state, dnode.children[0].get(), true, stack) ||
        stack.src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<const Expression *> top_e, kp;
    for (size_t k = 0u; k < dnode.expressions.size(); ++k) { top_e.push_back(dnode.expressions[k].get()); kp.push_back(dnode.expressions[k].get()); }
    for (size_t o = 0u; o < an.non_key_count; ++o) top_e.push_back(dnode.orders[an.non_key_order_idx[o]].expression.get());
    if (!ValidateMidProjsStrict(stack, top_e)) return false;

    std::unordered_set<uint64_t> nbinds; std::unordered_set<idx_t> nrefs; bool bad = false;
    vector<unique_ptr<Expression>> ikeys; std::vector<const Expression *> ikp, iop;
    for (size_t k = 0u; k < dnode.expressions.size(); ++k) {
        unique_ptr<Expression> cp;
        if (!InlineNormalizeStoreExpr(stack, *dnode.expressions[k], 256u, cp) || ExprContainsErrorFunction(*cp) || !IsOrdDistKeyEligibleType(cp->return_type) ||
            !ast_analysis::CollectExprRefsAst(*cp, nbinds, nrefs, bad) || bad || !nrefs.empty()) return false;
        ikp.push_back(cp.get()); ikeys.push_back(std::move(cp));
    }
    unique_ptr<Expression> iords[2]; bool ed[2] = {false, false}, enf[2] = {false, false}; size_t eoc = 0u;
    for (size_t o = 0u; o < an.non_key_count; ++o) {
        unique_ptr<Expression> co;
        if (!InlineNormalizeStoreExpr(stack, *dnode.orders[an.non_key_order_idx[o]].expression, 256u, co) || ExprContainsErrorFunction(*co) || !IsOrdDistOrderEligibleType(co->return_type)) return false;
        bool red = false;
        for (size_t k = 0u; !red && k < ikeys.size(); ++k) red = (co->return_type == ikeys[k]->return_type && co->Equals(*ikeys[k]));
        for (size_t p = 0u; !red && p < eoc; ++p) red = (co->return_type == iords[p]->return_type && co->Equals(*iords[p]));
        if (!red) {
            if (!ast_analysis::CollectExprRefsAst(*co, nbinds, nrefs, bad) || bad || !nrefs.empty()) return false;
            iop.push_back(co.get()); iords[eoc] = std::move(co); ed[eoc] = an.is_desc[o]; enf[eoc] = an.nulls_first[o]; ++eoc;
        }
    }

    // For TOP_N, inline outer sort order expressions to base store bindings so we ONLY materialize sort-key columns.
    vector<unique_ptr<Expression>> inlined_top_ords;
    std::unordered_set<uint64_t> obinds;
    if (is_topn) {
        std::vector<std::unordered_map<uint64_t, size_t>> obmaps(outer_projs.size());
        for (size_t p = 0u; p < outer_projs.size(); ++p)
            for (size_t i = 0u; i < outer_projs[p]->output_bindings.size(); ++i) obmaps[p][PackBindingKey(outer_projs[p]->output_bindings[i])] = i;
        for (size_t o = 0u; o < top_node.orders.size(); ++o) {
            if (!top_node.orders[o].expression) return false;
            CheckNonBinaryCollationOrThrow(*top_node.orders[o].expression);
            if (top_node.orders[o].expression->IsVolatile() || top_node.orders[o].expression->HasSubquery() ||
                ExprContainsErrorFunction(*top_node.orders[o].expression)) return false;
            unique_ptr<Expression> cp = top_node.orders[o].expression->Copy(); size_t bud = 256u;
            for (size_t p = 0u; p < outer_projs.size(); ++p) if (!InlineSingleProjLayer(cp, *outer_projs[p], obmaps[p], bud)) return false;
            // Remap DISTINCT output bindings -> DISTINCT child bindings if they differ.
            if (dnode.output_bindings.size() == dnode.children[0]->output_bindings.size() &&
                dnode.output_bindings != dnode.children[0]->output_bindings) {
                std::unordered_map<uint64_t, ColumnBinding> dbmap;
                for (size_t i = 0u; i < dnode.output_bindings.size(); ++i) dbmap[PackBindingKey(dnode.output_bindings[i])] = dnode.children[0]->output_bindings[i];
                std::function<void(Expression &)> remap = [&](Expression &e) {
                    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                        auto &cr = e.Cast<BoundColumnRefExpression>();
                        auto it = dbmap.find(PackBindingKey(cr.binding));
                        if (it != dbmap.end()) cr.binding = it->second;
                        return;
                    }
                    ExpressionIterator::EnumerateChildren(e, [&](Expression &ch) { remap(ch); });
                };
                remap(*cp);
            }
            unique_ptr<Expression> norm;
            std::unordered_set<idx_t> orefs; bool obad = false;
            if (!InlineNormalizeStoreExpr(stack, *cp, 256u, norm)) return false;
            CheckNonBinaryCollationOrThrow(*norm);
            if (norm->IsVolatile() || norm->HasSubquery() || ExprContainsErrorFunction(*norm) ||
                !IsOrdDistOrderEligibleType(norm->return_type) || norm->return_type.id() == LogicalTypeId::TIME_TZ ||
                !ast_analysis::CollectExprRefsAst(*norm, obinds, orefs, obad) || obad || !orefs.empty()) return false;
            inlined_top_ords.push_back(std::move(norm));
        }
    }

    if (lim == 0ULL) { out_table = MakeEmptyTableFromSchema(top_node.output_types, top_node.output_bindings, state.device_id); return true; }

    std::vector<StoreColSpec> ws; vector<ColumnBinding> wb;
    for (auto it = nbinds.begin(); it != nbinds.end(); ++it) { auto bi = stack.base_bind_to_slot.find(*it); if (bi == stack.base_bind_to_slot.end()) return false; ws.push_back(stack.base_specs[bi->second]); wb.push_back(stack.base_bindings[bi->second]); }
    StoreScanFilterState fs;
    if (!EvalStoreScanFilterToLazyMaskOrIds(state, stack, fs)) return false;
    if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(top_node.output_types, top_node.output_bindings, state.device_id); return true; }
    DeviceTable wbase, wtbl; bool emp = false;
    if (!MaterializeStoreWorkBase(state, stack, fs, ws, wb, false, "TopNOverOrderedDistinctOn:compact_mask", wbase) ||
        !EvalOrdDistWorkWithRetry(state, wbase, ikp, iop, fs.use_lazy_filter_mask, [&](bool &eo) { if (!MaterializeStoreWorkBase(state, stack, fs, ws, wb, true, "TopNOverOrderedDistinctOn:compact_mask", wbase)) return false; eo = fs.empty_result; return true; }, wtbl, emp)) return false;
    if (emp) { out_table = MakeEmptyTableFromSchema(top_node.output_types, top_node.output_bindings, state.device_id); return true; }
    const uint64_t ndv = EstimateKeyExprsNdv(state, dnode.children[0].get(), kp, fs.eff_rows, dnode.has_estimated_cardinality ? dnode.estimated_cardinality : 0ULL);
    DeviceBuffer d_win, d_base; uint64_t og = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, wtbl, ikeys.size(), eoc, ed, enf, ndv, d_win, og)) return false;
    wtbl = DeviceTable(); wbase = DeviceTable();
    if (!og || off >= og) { out_table = MakeEmptyTableFromSchema(top_node.output_types, top_node.output_bindings, state.device_id); return true; }

    const DeviceBuffer *base_buf = &d_win;
    if (fs.has_sel && !fs.use_lazy_filter_mask) {
        MapLocalRowIdsThroughSelection(state, fs.d_surv_ids, fs.surviving, d_win, og, d_base, "TopNOverOrderedDistinctOn:map_win_rids");
        d_win.Reset(); base_buf = &d_base;
    }

    DeviceBuffer d_final; uint64_t final_n = 0ULL;
    if (is_limit) {
        final_n = std::min<uint64_t>(lim, og - off);
        d_final.Allocate(final_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(DeviceMemcpyD2D(GetPrimitivesApi(), d_final.Data(), base_buf->As<uint32_t>() + off, final_n * sizeof(uint32_t), state.device_id),
                        "TopNOverOrderedDistinctOn:slice_limit_rids");
    } else {
        std::vector<StoreColSpec> ospecs; vector<ColumnBinding> obinds_v;
        for (auto it = obinds.begin(); it != obinds.end(); ++it) {
            auto bi = stack.base_bind_to_slot.find(*it); if (bi == stack.base_bind_to_slot.end()) return false;
            ospecs.push_back(stack.base_specs[bi->second]); obinds_v.push_back(stack.base_bindings[bi->second]);
        }
        std::vector<DeviceColumn> ocols;
        if (!ospecs.empty() && !MaterializeSelectedStoreColsOnGpu(state, stack.src, ospecs, base_buf->As<int32_t>(), og, fs.resident_refs, ocols, base_buf)) return false;
        DeviceTable obase; obase.row_count = og; obase.device_id = state.device_id; obase.bindings = obinds_v; obase.columns = std::move(ocols);
        DeviceTable ktbl; ktbl.row_count = og; ktbl.device_id = state.device_id;
        std::vector<TenzzaSortKeySpec> ksp; ksp.reserve(inlined_top_ords.size());
        for (size_t o = 0u; o < inlined_top_ords.size(); ++o) {
            TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
            ks.order_flags = gpu_micro::EncodeOrderFlags(top_node.orders[o].type, top_node.orders[o].null_order);
            DeviceColumn sc = EvaluateExprOnGpu(state, obase, *inlined_top_ords[o], ExprLoweringSite::PROJECTION);
            if (sc.IsTransientDict()) EnsureFlatOnGpu(sc, state.device_id);
            ktbl.columns.push_back(std::move(sc));
            ksp.push_back(ks);
        }
        obase = DeviceTable();
        std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kv);
        const uint64_t ocap = std::min<uint64_t>(lim, og - off);
        TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u;
        pl.has_limit = 1u; pl.limit_k = ocap; pl.offset_m = off; pl.keys = &ksp[0];
        DeviceBuffer d_top_idx(ocap * sizeof(uint32_t), state.device_id);
        DispatchSortMultiKey(kd, pl, d_top_idx.As<uint32_t>(), &final_n, state.device_id);
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL);
        ktbl = DeviceTable();
        if (!final_n) { out_table = MakeEmptyTableFromSchema(top_node.output_types, top_node.output_bindings, state.device_id); return true; }
        MapLocalRowIdsThroughSelection(state, *base_buf, og, d_top_idx, final_n, d_final, "TopNOverOrderedDistinctOn:map_topn_rids");
    }

    DeviceTable stage;
    if (!LateMaterializeStoreRowsAndReplayProjs(state, stack, fs, d_final.As<int32_t>(), &d_final, final_n, dnode.output_types, dnode.output_bindings, "TopNOverOrderedDistinctOn:host_direct_d2h", stage)) return false;
    for (size_t p = outer_projs.size(); p > 0u; --p) {
        EnsureHostTableUploadedToGpu(state, stage);
        stage = ExecuteWssProjWithInput(state, *outer_projs[p - 1u], std::move(stage));
    }
    if (is_topn && !top_node.projection_map.empty()) {
        EnsureHostTableUploadedToGpu(state, stage);
        DeviceTable mapped; mapped.row_count = stage.row_count; mapped.device_id = state.device_id; mapped.bindings = top_node.output_bindings;
        mapped.columns.reserve(top_node.projection_map.size());
        for (size_t i = 0u; i < top_node.projection_map.size(); ++i) mapped.columns.push_back(ShareColumn(stage.columns[top_node.projection_map[i]]));
        stage = std::move(mapped);
    } else {
        stage.bindings = top_node.output_bindings;
    }
    out_table = std::move(stage);
    return true;
}
#endif

bool TryExecuteOrderedDistinctOnAsArgMinMax(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, DeviceTable &out_table) {
    OrderedDistinctAnalysis an; if (!AnalyzeOrderedDistinctNode(state, node, an)) return false;
    if (!input.row_count) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    if (input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    std::vector<const Expression *> kp, op; bool pc = false;
    for (size_t k = 0u; k < node.expressions.size(); ++k) { kp.push_back(node.expressions[k].get()); pc = pc || (node.expressions[k] && ExprContainsErrorFunction(*node.expressions[k])); }
    for (size_t o = 0u; o < an.non_key_count; ++o) { op.push_back(node.orders[an.non_key_order_idx[o]].expression.get()); pc = pc || ExprContainsErrorFunction(*op.back()); }
    if (input.has_filter_bitmask && pc) { EnsureCompactedOnGpu(input, state.device_id); if (!input.row_count) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; } }
    DeviceTable wtbl; bool emp = false;
    if (!EvalOrdDistWorkWithRetry(state, input, kp, op, input.has_filter_bitmask, [&](bool &eo) { EnsureCompactedOnGpu(input, state.device_id); eo = !input.row_count; return true; }, wtbl, emp)) return false;
    uint64_t eff = EffRowsFast(input), pop = 0ULL;
    if (!emp && input.has_filter_bitmask && !input.has_filter_surviving_count && input.row_count >= 65536ULL && !input.filter_bitmask.Empty() && TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, pop)) eff = std::min<uint64_t>(pop, input.row_count);
    if (emp || !eff) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    const uint64_t ndv = EstimateKeyExprsNdv(state, node.children[0].get(), kp, eff, node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL);
    DeviceBuffer d_win; uint64_t og = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, wtbl, node.expressions.size(), an.non_key_count, an.is_desc, an.nulls_first, ndv, d_win, og)) return false;
    if (!og) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable out = GatherTable(input, d_win.As<int32_t>(), og, false, state.device_id); out.bindings = node.output_bindings; out_table = std::move(out); return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
