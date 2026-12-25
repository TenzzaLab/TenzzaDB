// SPDX-License-Identifier: Apache-2.0
// Single-Pass GPU ARG_MIN / ARG_MAX for Ordered DISTINCT ON (exact NULLS FIRST/LAST,
// tie-break safety, filter_bitmask zero-copy, and StoreScan late materialization).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "planner/gpu_cost_model.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_join_api.h"
#include "tenzza_types.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

using namespace window_sort_setop_detail;

namespace {

inline bool IsOrdDistKeyEligibleType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id != LogicalTypeId::INTERVAL && id != LogicalTypeId::LIST && id != LogicalTypeId::STRUCT &&
           id != LogicalTypeId::MAP && id != LogicalTypeId::ARRAY;
}
inline bool IsOrdDistOrderEligibleType(const LogicalType &t) {
    if (t.id() == LogicalTypeId::SQLNULL) return true;
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!IsOrdDistKeyEligibleType(t) || !TryMapLogicalTypeToBridgeDType(t, dt)) return false;
    return dt <= TENZZA_DTYPE_VARCHAR;
}
inline void PrepareAggWorkCol(ExecRuntimeState &state, DeviceColumn &col) {
    if (col.IsNativeNested()) col = EncodeNativeNestedSortKeyOnGpu(col, state.device_id);
    else if (col.IsTransientDict()) col = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
    else if (col.IsIndexedStoreRef()) col = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
    else if (col.IsStoreRef() && (state.device_id != 0 || col.dtype == TENZZA_DTYPE_I128)) EnsureFlatOnGpu(col, state.device_id);
}

bool ResolveDirectChildSlot(const Expression &e, const ExecNode &child, size_t &slot_out) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = e.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        for (size_t c = 0u; c < child.output_bindings.size(); ++c) if (child.output_bindings[c] == cr.binding) { slot_out = c; return true; }
    } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = e.Cast<BoundReferenceExpression>().index;
        if (idx < child.output_bindings.size()) { slot_out = static_cast<size_t>(idx); return true; }
    }
    return false;
}
inline bool ExprsSemanticallyEqualOnChild(const Expression &a, const Expression &b, const ExecNode &ch) {
    if (a.return_type != b.return_type) return false;
    size_t sa = 0u, sb = 0u;
    return a.Equals(b) || (ResolveDirectChildSlot(a, ch, sa) && ResolveDirectChildSlot(b, ch, sb) && sa == sb);
}

struct OrderedDistinctAnalysis {
    bool eligible; size_t non_key_count, non_key_order_idx[2]; bool is_desc[2], nulls_first[2];
    OrderedDistinctAnalysis() : eligible(false), non_key_count(0u) {
        non_key_order_idx[0] = non_key_order_idx[1] = 0u; is_desc[0] = is_desc[1] = nulls_first[0] = nulls_first[1] = false;
    }
};

void ResolveOrderDirAndNulls(ClientContext &client, const ExecOrderSpec &ord, bool &desc, bool &nf) {
    const auto &opts = DBConfig::GetConfig(client).options;
    desc = (((ord.type == OrderType::ORDER_DEFAULT) ? opts.default_order_type : ord.type) == OrderType::DESCENDING);
    if (ord.null_order == OrderByNullType::NULLS_FIRST) { nf = true; return; }
    if (ord.null_order == OrderByNullType::NULLS_LAST) { nf = false; return; }
    const auto dn = opts.default_null_order;
    nf = (dn == DefaultOrderByNullType::NULLS_FIRST) ? true
         : (dn == DefaultOrderByNullType::NULLS_LAST) ? false
         : (dn == DefaultOrderByNullType::NULLS_FIRST_ON_ASC_LAST_ON_DESC ? !desc : desc);
}

bool AnalyzeOrderedDistinctNode(ExecRuntimeState &state, const ExecNode &node, OrderedDistinctAnalysis &out) {
    out = OrderedDistinctAnalysis();
    if (IsWssTier1Base(state, &node.phys_plan) || !state.forced_variant.empty() || node.orders.empty() ||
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
    for (size_t i = 0u; i < nk; ++i) {
        if (!IsOrdDistOrderEligibleType(node.orders[nki[i]].expression->return_type)) return false;
        out.non_key_order_idx[i] = nki[i];
        ResolveOrderDirAndNulls(state.exec_ctx.client, node.orders[nki[i]], out.is_desc[i], out.nulls_first[i]);
    }
    out.non_key_count = nk; out.eligible = true; return true;
}

uint64_t ComputeSafeOrderedDistinctGroupCap(int32_t dev, uint64_t eff, uint64_t ndv, uint64_t bpg) {
    if (eff == 0ULL) return 1ULL;
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(dev);
    const uint64_t vcap = std::max<uint64_t>(1024ULL, std::max<uint64_t>(64ULL << 20, ((hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (4ULL << 30)) / 6ULL) / std::max<uint64_t>(8ULL, bpg));
    const uint64_t pad = ndv / 4ULL + 64ULL;
    const uint64_t tgt = (ndv > 0ULL) ? ((ndv <= std::numeric_limits<uint64_t>::max() - pad) ? (ndv + pad) : eff) : std::min<uint64_t>(eff, 1048576ULL);
    return std::max<uint64_t>(1ULL, std::min<uint64_t>(std::min<uint64_t>(std::max<uint64_t>(64ULL, tgt), eff), vcap));
}

DeviceBuffer BuildIsNullBitmaskOnGpu(ExecRuntimeState &state, const DeviceColumn &col) {
    DeviceTable t; t.row_count = col.row_count; t.device_id = state.device_id; t.columns.push_back(ShareColumn(col));
    unique_ptr<BoundOperatorExpression> e = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
    e->children.push_back(make_uniq<BoundReferenceExpression>(col.logical_type, 0u));
    DeviceBuffer b = PackBoolColumnToBitmaskOnGpu(EvaluateExprOnGpu(state, t, *e, ExprLoweringSite::WHERE_FILTER), state.device_id);
    state.RecordKernelLaunch(1ULL); return b;
}

DeviceColumn CoalesceTwoI32ColsOnGpu(ExecRuntimeState &state, const DeviceColumn &a, const DeviceColumn &b) {
    DeviceTable t; t.row_count = a.row_count; t.device_id = state.device_id; t.columns.push_back(ShareColumn(a)); t.columns.push_back(ShareColumn(b));
    unique_ptr<BoundOperatorExpression> e = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_COALESCE, LogicalType::INTEGER);
    e->children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0u));
    e->children.push_back(make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 1u));
    DeviceColumn m = EvaluateExprOnGpu(state, t, *e, ExprLoweringSite::PROJECTION); EnsureFlatOnGpu(m, state.device_id); return m;
}

bool SelectOrderedDistinctWinRowIds(ExecRuntimeState &state, DeviceTable &wtbl, size_t nkeys, bool has_ord,
                                    size_t ord_idx, bool is_desc, bool nf, uint64_t ndv,
                                    DeviceBuffer &d_win, uint64_t &og) {
    og = 0ULL; d_win.Reset();
    if (wtbl.row_count == 0ULL) return true;
    const size_t tot = has_ord ? (ord_idx + 1u) : nkeys;
    if (wtbl.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || !nkeys || nkeys > TENZZA_AGG_MAX_KEYS || tot > wtbl.columns.size()) return false;
    const uint64_t eff = (wtbl.has_filter_bitmask && wtbl.has_filter_surviving_count && wtbl.filter_surviving_count <= wtbl.row_count) ? wtbl.filter_surviving_count : wtbl.row_count;
    if (eff == 0ULL) return true;
    for (size_t c = 0u; c < tot; ++c) PrepareAggWorkCol(state, wtbl.columns[c]);

    std::vector<TenzzaAggKeySpec> kspecs(nkeys);
    for (size_t k = 0u; k < nkeys; ++k) { std::memset(&kspecs[k], 0, sizeof(TenzzaAggKeySpec)); kspecs[k].col_idx = static_cast<uint32_t>(k); }
    if (!has_ord || wtbl.columns[ord_idx].logical_type.id() == LogicalTypeId::SQLNULL) {
        std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
        DeviceBuffer dr; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
        RunGroupedAggWithRetry(state, wtbl, kspecs, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false, nullptr, dr, ok, oa, rd);
        og = rd.out_num_groups; if (og > 0ULL) d_win = std::move(dr); return true;
    }

    const DeviceColumn &ocol = wtbl.columns[ord_idx]; DeviceBuffer vnull; bool need_nf = false;
    if (nf && (!ocol.IsFlat() || ocol.has_nulls)) {
        vnull = BuildIsNullBitmaskOnGpu(state, ocol); uint64_t nc = 0ULL;
        if (!TryCountBitmaskSetBitsOnGpu(state, vnull, wtbl.row_count, nc) || nc > 0ULL) need_nf = true; else vnull.Reset();
    }
    const uint32_t ri_slot = static_cast<uint32_t>(wtbl.columns.size());
    { DeviceColumn rc; rc.logical_type = LogicalType::INTEGER; rc.dtype = TENZZA_DTYPE_I32; rc.row_count = wtbl.row_count; rc.device_id = state.device_id; rc.data = MakeArangeI32OnGpu(0LL, wtbl.row_count, state.device_id); wtbl.columns.push_back(std::move(rc)); }

    const TenzzaAggOpKind aop = is_desc ? TENZZA_AGG_OP_ARG_MAX : TENZZA_AGG_OP_ARG_MIN;
    const bool need_rep = !need_nf && !nf; const size_t na = need_nf ? 2u : 1u;
    std::vector<TenzzaAggSpec> as(na); std::vector<TenzzaAggExtSpec> es(na);
    std::memset(&as[0], 0, na * sizeof(TenzzaAggSpec)); std::memset(&es[0], 0, na * sizeof(TenzzaAggExtSpec));
    if (need_nf) {
        as[0].agg_op = TENZZA_AGG_OP_MIN; as[0].value_col_idx = ri_slot; as[0].has_filter_mask = 1u; as[0].d_filter_bitmask_or_null = vnull.As<uint64_t>();
        as[1].agg_op = static_cast<int32_t>(aop); as[1].value_col_idx = ri_slot; es[1].order_col_idx = static_cast<uint32_t>(ord_idx);
    } else { as[0].agg_op = static_cast<int32_t>(aop); as[0].value_col_idx = ri_slot; es[0].order_col_idx = static_cast<uint32_t>(ord_idx); }

    std::vector<TenzzaColumnView> wv; for (size_t c = 0u; c < wtbl.columns.size(); ++c) wv.push_back(wtbl.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc wd{}; wd.num_cols = static_cast<uint32_t>(wv.size()); wd.row_count = wtbl.row_count; wd.cols = &wv[0];
    TenzzaAggPlanDesc plan{}; plan.variant_hint = TENZZA_AGG_VARIANT_AUTO; plan.num_keys = static_cast<uint32_t>(nkeys);
    plan.num_aggs = static_cast<uint32_t>(na); plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    plan.keys = &kspecs[0]; plan.aggs = &as[0]; plan.d_global_filter_bitmask_or_null = wtbl.has_filter_bitmask ? wtbl.filter_bitmask.As<uint64_t>() : nullptr;

    uint64_t cap = ComputeSafeOrderedDistinctGroupCap(state.device_id, eff, ndv, static_cast<uint64_t>(na) * 5ULL + (need_rep ? 4ULL : 0ULL));
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    DeviceBuffer d_rep; std::vector<DeviceColumn> oa; TenzzaAggResultDesc rdesc{}; bool ok = false;
    for (int att = 0; att < 20; ++att) {
        plan.ndv_hint = (att > 0) ? cap : ((ndv > 0ULL) ? std::min<uint64_t>(eff, ndv) : 0ULL);
        if (need_rep) d_rep.Allocate(cap * sizeof(uint32_t), state.device_id); else d_rep.Reset();
        oa.clear(); std::vector<TenzzaColumnView> av(na);
        for (size_t a = 0u; a < na; ++a) { oa.push_back(AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, cap, 0ULL, true, state.device_id)); av[a] = oa[a].MakeMutableView(); }
        std::memset(&rdesc, 0, sizeof(rdesc)); rdesc.capacity_groups = cap; rdesc.d_rep_row_ids_out = need_rep ? d_rep.As<uint32_t>() : nullptr; rdesc.out_agg_cols = &av[0];
        const int32_t rc = api.agg_eval_ext(&wd, &plan, &es[0], &rdesc, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            const uint64_t nxt = (rdesc.out_num_groups > cap) ? rdesc.out_num_groups : std::min<uint64_t>(eff, std::max<uint64_t>(cap * 2ULL, 64ULL));
            if (nxt <= cap) return false; cap = nxt; continue;
        }
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc == TENZZA_AGG_ERR_NON_BINARY_COLLATION) ThrowOnAggStatus(rc);
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED || rc == TENZZA_AGG_ERR_DEVICE_ALLOC || rc == TENZZA_AGG_ERR_OVERFLOW) return false;
        ThrowOnAggStatus(rc);
        for (size_t a = 0u; a < na; ++a) { oa[a].row_count = rdesc.out_num_groups; oa[a].byte_count = av[a].byte_count; oa[a].has_nulls = (av[a].has_nulls != 0u); }
        ok = true; break;
    }
    if (!ok) return false;
    state.RecordVariant("agg.a4_global_hash", "distinct_on_arg_minmax"); state.RecordKernelLaunch(1ULL);
    og = rdesc.out_num_groups; if (og == 0ULL) return true;
    if (need_nf) d_win = std::move(CoalesceTwoI32ColsOnGpu(state, oa[0], oa[1]).data);
    else if (need_rep && oa[0].has_nulls) {
        DeviceColumn rep; rep.logical_type = LogicalType::INTEGER; rep.dtype = TENZZA_DTYPE_I32; rep.row_count = og; rep.device_id = state.device_id; rep.data = d_rep.Share();
        d_win = std::move(CoalesceTwoI32ColsOnGpu(state, oa[0], rep).data);
    } else d_win = std::move(oa[0].data);
    return true;
}

bool GetPackBitInfo(const DeviceColumn &c, uint32_t &b, bool &sig, int64_t &bias) {
    b = 0u; sig = false; bias = 0LL;
    switch (c.dtype) {
    case TENZZA_DTYPE_BOOL: b = 1u; return true;
    case TENZZA_DTYPE_I8: b = 8u; sig = true; bias = 128LL; return true;
    case TENZZA_DTYPE_U8: b = 8u; return true;
    case TENZZA_DTYPE_I16: b = 16u; sig = true; bias = 32768LL; return true;
    case TENZZA_DTYPE_U16: b = 16u; return true;
    case TENZZA_DTYPE_I32: b = 32u; sig = true; bias = 2147483648LL; return true;
    case TENZZA_DTYPE_U32: b = 32u; return true;
    default: return false;
    }
}

bool TryPackTwoOrderColsToU64OnGpu(ExecRuntimeState &state, const DeviceColumn &v0, const DeviceColumn &v1,
                                   const bool desc[2], const bool nf[2], DeviceColumn &out) {
    uint32_t w0 = 0u, w1 = 0u; bool s0 = false, s1 = false; int64_t b0 = 0LL, b1 = 0LL;
    if (!GetPackBitInfo(v0, w0, s0, b0) || !GetPackBitInfo(v1, w1, s1, b1) || w0 + w1 > 64u) return false;
    bool nn0 = (!v0.IsFlat() || v0.has_nulls), nn1 = (!v1.IsFlat() || v1.has_nulls);
    if (w0 + (nn0 ? 1u : 0u) + w1 + (nn1 ? 1u : 0u) > 64u) {
        if (nn0) { uint64_t nc = 0ULL; if (TryCountBitmaskSetBitsOnGpu(state, BuildIsNullBitmaskOnGpu(state, v0), v0.row_count, nc) && nc == 0ULL) nn0 = false; }
        if (nn1 && (w0 + (nn0 ? 1u : 0u) + w1 + 1u > 64u)) { uint64_t nc = 0ULL; if (TryCountBitmaskSetBitsOnGpu(state, BuildIsNullBitmaskOnGpu(state, v1), v1.row_count, nc) && nc == 0ULL) nn1 = false; }
        if (w0 + (nn0 ? 1u : 0u) + w1 + (nn1 ? 1u : 0u) > 64u) return false;
    }
    TenzzaExprProgramDesc prog{}; uint16_t pc = 0u;
    auto emit = [&](uint8_t sl, TenzzaDType dt, uint32_t w, bool sig, int64_t bias, bool d, bool n_f, bool nn, uint8_t dst) {
        const uint8_t ru = (!d && !nn) ? dst : 4u;
        SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_COLUMN, 2u, sl, 0u, 0u, static_cast<uint8_t>(dt));
        if (sig) {
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CAST, 3u, 2u, 0u, 0u, TENZZA_DTYPE_I64);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_I64, bias);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_ADD, 3u, 3u, 5u, 0u, TENZZA_DTYPE_I64);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CAST, ru, 3u, 0u, 0u, TENZZA_DTYPE_U64);
        } else SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CAST, ru, 2u, 0u, 0u, TENZZA_DTYPE_U64);
        if (d) {
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_U64, static_cast<int64_t>((w == 64u) ? ~0ULL : ((1ULL << w) - 1ULL)));
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_XOR, nn ? 4u : dst, ru, 5u, 0u, TENZZA_DTYPE_U64);
        }
        if (nn) {
            const int64_t fl = static_cast<int64_t>(1ULL << w);
            if (n_f) {
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_U64, fl);
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_OR, 4u, 4u, 5u, 0u, TENZZA_DTYPE_U64);
                SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_U64, 0LL);
            } else SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_U64, fl);
            SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_COALESCE, dst, 4u, 5u, 0u, TENZZA_DTYPE_U64);
        }
    };
    emit(0u, v0.dtype, w0, s0, b0, desc[0], nf[0], nn0, 0u);
    emit(1u, v1.dtype, w1, s1, b1, desc[1], nf[1], nn1, 1u);
    SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_CONSTANT, 5u, 0u, 0u, 0u, TENZZA_DTYPE_U64, static_cast<int64_t>(w1 + (nn1 ? 1u : 0u)));
    SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_SHL, 4u, 0u, 5u, 0u, TENZZA_DTYPE_U64);
    SetJoinInstr(prog.instructions[pc++], TENZZA_EOP_BIT_OR, 0u, 4u, 1u, 0u, TENZZA_DTYPE_U64);
    prog.num_instructions = pc; prog.output_reg = 0u; prog.output_dtype = TENZZA_DTYPE_U64; prog.num_inputs = 2u; prog.max_live_regs = 6u;
    std::vector<const DeviceColumn *> ins(2u); ins[0] = &v0; ins[1] = &v1;
    out = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::UBIGINT); EnsureFlatOnGpu(out, state.device_id);
    return true;
}

bool SelectTwoKeyTieBreakWinRowIds(ExecRuntimeState &state, DeviceTable &wtbl, size_t nkeys,
                                   const bool desc[2], const bool nf[2], uint64_t ndv,
                                   DeviceBuffer &d_win, uint64_t &og) {
    og = 0ULL; d_win.Reset();
    if (wtbl.row_count == 0ULL) return true;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (wtbl.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || !api.HasHashJoin() ||
        !nkeys || nkeys > TENZZA_AGG_MAX_KEYS || nkeys + 1u > TENZZA_JOIN_MAX_KEYS || nkeys + 2u > wtbl.columns.size()) return false;
    const uint64_t eff = (wtbl.has_filter_bitmask && wtbl.has_filter_surviving_count && wtbl.filter_surviving_count <= wtbl.row_count) ? wtbl.filter_surviving_count : wtbl.row_count;
    if (eff == 0ULL) return true;
    for (size_t c = 0u; c < nkeys + 2u; ++c) {
        if (c < nkeys && wtbl.columns[c].logical_type.id() == LogicalTypeId::SQLNULL) return false;
        PrepareAggWorkCol(state, wtbl.columns[c]);
    }
    const DeviceColumn &v0 = wtbl.columns[nkeys]; const bool track_nf0 = nf[0] && (!v0.IsFlat() || v0.has_nulls);
    std::vector<TenzzaAggKeySpec> p1k(nkeys);
    for (size_t k = 0u; k < nkeys; ++k) { std::memset(&p1k[k], 0, sizeof(TenzzaAggKeySpec)); p1k[k].col_idx = static_cast<uint32_t>(k); }
    std::vector<TenzzaAggSpec> p1a; std::vector<LogicalType> p1t; std::vector<TenzzaDType> p1d; std::vector<uint64_t> p1v;
    TenzzaAggSpec ext{}; ext.agg_op = static_cast<int32_t>(desc[0] ? TENZZA_AGG_OP_MAX : TENZZA_AGG_OP_MIN); ext.value_col_idx = static_cast<uint32_t>(nkeys);
    p1a.push_back(ext); p1t.push_back(v0.logical_type); p1d.push_back(v0.dtype); p1v.push_back((v0.dtype == TENZZA_DTYPE_VARCHAR) ? 4096ULL : 0ULL);
    if (track_nf0) {
        TenzzaAggSpec cs{}, cv{}; cs.agg_op = TENZZA_AGG_OP_COUNT_STAR; cv.agg_op = TENZZA_AGG_OP_COUNT; cv.value_col_idx = static_cast<uint32_t>(nkeys);
        p1a.push_back(cs); p1a.push_back(cv); p1t.insert(p1t.end(), 2u, LogicalType::BIGINT); p1d.insert(p1d.end(), 2u, TENZZA_DTYPE_I64); p1v.insert(p1v.end(), 2u, 0ULL);
    }
    GroupedAggExecOptions gopts; gopts.estimated_ndv = ndv;
    DeviceBuffer d_rep; std::vector<DeviceColumn> p1ok, p1oa; TenzzaAggResultDesc p1r{};
    RunGroupedAggWithRetry(state, wtbl, p1k, p1a, p1t, p1d, p1v, TENZZA_AGG_VARIANT_AUTO, true, &gopts, d_rep, p1ok, p1oa, p1r);
    const uint64_t gcnt = p1r.out_num_groups; if (gcnt == 0ULL) return true;

    DeviceColumn v0w = std::move(p1oa[0]);
    if (track_nf0) {
        TenzzaExprProgramDesc eq{}; eq.num_instructions = 3u; eq.output_reg = 2u; eq.output_dtype = TENZZA_DTYPE_BOOL; eq.num_inputs = 2u; eq.max_live_regs = 3u;
        SetJoinInstr(eq.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I64);
        SetJoinInstr(eq.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_I64);
        SetJoinInstr(eq.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
        std::vector<const DeviceColumn *> ei(2u); ei[0] = &p1oa[1]; ei[1] = &p1oa[2];
        DeviceBuffer dnn = PackBoolColumnToBitmaskOnGpu(RunCompiledProgramOnGpu(state, eq, ei, LogicalType::BOOLEAN), state.device_id);
        state.RecordKernelLaunch(1ULL); uint64_t nng = 0ULL;
        if (!TryCountBitmaskSetBitsOnGpu(state, dnn, gcnt, nng) || nng < gcnt) {
            EnsureFlatOnGpu(v0w, state.device_id);
            v0w.valid_bits = (v0w.has_nulls && !v0w.valid_bits.Empty()) ? IntersectBitmasksOnGpu(v0w.valid_bits, dnn, gcnt, state.device_id) : std::move(dnn);
            v0w.has_nulls = true;
        }
    }

    const uint32_t jnk = static_cast<uint32_t>(nkeys + 1u);
    std::vector<DeviceColumn> bc, pc;
    for (size_t k = 0u; k < nkeys; ++k) { bc.push_back(std::move(p1ok[k])); pc.push_back(ShareColumn(wtbl.columns[k])); }
    bc.push_back(std::move(v0w)); pc.push_back(ShareColumn(wtbl.columns[nkeys]));
    std::vector<TenzzaColumnView> bv(jnk), pv(jnk); std::vector<TenzzaJoinKeySpec> jk(jnk);
    for (uint32_t c = 0u; c < jnk; ++c) {
        if (bc[c].dtype != pc[c].dtype) return false;
        if (JoinNeedsFlatKey(bc[c], state.device_id, false)) EnsureFlatOnGpu(bc[c], state.device_id);
        if (JoinNeedsFlatKey(pc[c], state.device_id, false)) EnsureFlatOnGpu(pc[c], state.device_id);
        bv[c] = bc[c].MakeViewAllowIndexed(); pv[c] = pc[c].MakeViewAllowIndexed();
        std::memset(&jk[c], 0, sizeof(TenzzaJoinKeySpec)); jk[c].build_col_idx = c; jk[c].probe_col_idx = c; jk[c].is_not_distinct_from = 1u; jk[c].cmp_op = TENZZA_JOIN_CMP_EQ;
    }
    TenzzaTableDesc bd{}; bd.num_cols = jnk; bd.row_count = gcnt; bd.cols = &bv[0];
    TenzzaTableDesc pd{}; pd.num_cols = jnk; pd.row_count = wtbl.row_count; pd.cols = &pv[0];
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
    const uint64_t tcnt = jr.out_match_count; if (tcnt == 0ULL) return true;

    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (tcnt == gcnt) {
        d_win.Allocate(tcnt * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.select_nonzero(nullptr, dtie.As<uint64_t>(), wtbl.row_count, d_win.As<uint32_t>(), &og, state.device_id),
                        "SelectTwoKeyTieBreakWinRowIds:unique_select");
        state.RecordKernelLaunch(1ULL); return true;
    }
    if (tcnt * 8ULL < wtbl.row_count) {
        DeviceBuffer trids(tcnt * sizeof(uint32_t), state.device_id); uint64_t sn = 0ULL;
        CheckPrimStatus(papi.select_nonzero(nullptr, dtie.As<uint64_t>(), wtbl.row_count, trids.As<uint32_t>(), &sn, state.device_id),
                        "SelectTwoKeyTieBreakWinRowIds:compact_ties");
        state.RecordKernelLaunch(1ULL); if (sn == 0ULL) return true;
        DeviceTable tw; tw.row_count = sn; tw.device_id = state.device_id;
        for (size_t k = 0u; k < nkeys; ++k) tw.columns.push_back(GatherColumn(wtbl.columns[k], trids.As<int32_t>(), sn, false, state.device_id));
        tw.columns.push_back(GatherColumn(wtbl.columns[nkeys + 1u], trids.As<int32_t>(), sn, false, state.device_id));
        DeviceBuffer dl;
        if (!SelectOrderedDistinctWinRowIds(state, tw, nkeys, true, nkeys, desc[1], nf[1], gcnt, dl, og)) return false;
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
                                         const bool desc[2], const bool nf[2], uint64_t ndv,
                                         DeviceBuffer &d_win, uint64_t &og) {
    if (nords == 0u) return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, false, nkeys, false, false, ndv, d_win, og);
    if (nords == 1u) return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, true, nkeys, desc[0], nf[0], ndv, d_win, og);
    if (nords != 2u || nkeys + 2u > wtbl.columns.size()) return false;
    const bool n0 = (wtbl.columns[nkeys].logical_type.id() == LogicalTypeId::SQLNULL), n1 = (wtbl.columns[nkeys + 1u].logical_type.id() == LogicalTypeId::SQLNULL);
    if (n0 && n1) return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, false, nkeys, false, false, ndv, d_win, og);
    if (n0) { wtbl.columns[nkeys] = std::move(wtbl.columns[nkeys + 1u]); wtbl.columns.pop_back(); return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, true, nkeys, desc[1], nf[1], ndv, d_win, og); }
    if (n1) { wtbl.columns.pop_back(); return SelectOrderedDistinctWinRowIds(state, wtbl, nkeys, true, nkeys, desc[0], nf[0], ndv, d_win, og); }
    DeviceColumn pk;
    if (TryPackTwoOrderColsToU64OnGpu(state, wtbl.columns[nkeys], wtbl.columns[nkeys + 1u], desc, nf, pk)) {
        DeviceTable pw; pw.row_count = wtbl.row_count; pw.device_id = state.device_id; ShareFilterBitmaskMeta(wtbl, pw);
        for (size_t k = 0u; k < nkeys; ++k) pw.columns.push_back(ShareColumn(wtbl.columns[k]));
        pw.columns.push_back(std::move(pk));
        return SelectOrderedDistinctWinRowIds(state, pw, nkeys, true, nkeys, false, false, ndv, d_win, og);
    }
    return SelectTwoKeyTieBreakWinRowIds(state, wtbl, nkeys, desc, nf, ndv, d_win, og);
}

template <typename CompactFn>
bool EvalOrdDistWorkWithRetry(ExecRuntimeState &state, DeviceTable &base, const std::vector<const Expression *> &kexprs,
                              const std::vector<const Expression *> &oexprs, bool has_lazy, CompactFn compact_fn,
                              DeviceTable &work_out, bool &empty_out) {
    empty_out = false;
    for (int pass = 0; pass < 2; ++pass) {
        try {
            work_out = DeviceTable(); work_out.row_count = base.row_count; work_out.device_id = state.device_id;
            ShareFilterBitmaskMeta(base, work_out); work_out.columns.reserve(kexprs.size() + oexprs.size() + 1u);
            for (size_t k = 0u; k < kexprs.size(); ++k) work_out.columns.push_back(EvaluateExprOnGpu(state, base, *kexprs[k], ExprLoweringSite::GROUP_BY_KEY));
            for (size_t o = 0u; o < oexprs.size(); ++o) work_out.columns.push_back(EvaluateExprOnGpu(state, base, *oexprs[o], ExprLoweringSite::AGG_INPUT));
            return true;
        } catch (const OutOfRangeException &) {
            if (pass == 0 && has_lazy) { if (!compact_fn(empty_out)) return false; if (empty_out) return true; continue; }
            throw;
        } catch (const ConversionException &) {
            if (pass == 0 && has_lazy) { if (!compact_fn(empty_out)) return false; if (empty_out) return true; continue; }
            throw;
        }
    }
    return false;
}

} // namespace

#ifdef TENZZA_PACKED_VARCHAR_130
bool TryExecuteOrderedDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table) {
    OrderedDistinctAnalysis an; if (!AnalyzeOrderedDistinctNode(state, node, an)) return false;
    StoreScanProjFilterStack stack; if (!PeelStoreScanProjFilterStack(state, node.children[0].get(), true, stack)) return false;
    if (stack.src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<const Expression *> top_e;
    for (size_t k = 0u; k < node.expressions.size(); ++k) top_e.push_back(node.expressions[k].get());
    for (size_t o = 0u; o < an.non_key_count; ++o) top_e.push_back(node.orders[an.non_key_order_idx[o]].expression.get());
    if (!ValidateMidProjsStrict(stack, top_e)) return false;

    std::unordered_set<uint64_t> nbinds; std::unordered_set<idx_t> nrefs; bool bad_ref = false;
    vector<unique_ptr<Expression>> ikeys; std::vector<const Expression *> ik_ptrs, io_ptrs;
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        unique_ptr<Expression> cp;
        if (!InlineNormalizeStoreExpr(stack, *node.expressions[k], 256u, cp) || ExprContainsErrorFunction(*cp) ||
            !IsOrdDistKeyEligibleType(cp->return_type) || !CollectExprRefsRecursive(*cp, nbinds, nrefs, bad_ref) ||
            bad_ref || !nrefs.empty()) return false;
        ik_ptrs.push_back(cp.get()); ikeys.push_back(std::move(cp));
    }
    unique_ptr<Expression> iords[2]; bool edesc[2] = {false, false}, enf[2] = {false, false}; size_t eoc = 0u;
    for (size_t o = 0u; o < an.non_key_count; ++o) {
        unique_ptr<Expression> co;
        if (!InlineNormalizeStoreExpr(stack, *node.orders[an.non_key_order_idx[o]].expression, 256u, co) ||
            ExprContainsErrorFunction(*co) || !IsOrdDistOrderEligibleType(co->return_type)) return false;
        bool red = false;
        for (size_t k = 0u; !red && k < ikeys.size(); ++k) red = (co->return_type == ikeys[k]->return_type && co->Equals(*ikeys[k]));
        for (size_t p = 0u; !red && p < eoc; ++p) red = (co->return_type == iords[p]->return_type && co->Equals(*iords[p]));
        if (!red) {
            if (!CollectExprRefsRecursive(*co, nbinds, nrefs, bad_ref) || bad_ref || !nrefs.empty()) return false;
            io_ptrs.push_back(co.get()); iords[eoc] = std::move(co); edesc[eoc] = an.is_desc[o]; enf[eoc] = an.nulls_first[o]; ++eoc;
        }
    }
    std::vector<StoreColSpec> wspecs; vector<ColumnBinding> wbinds;
    for (auto it = nbinds.begin(); it != nbinds.end(); ++it) {
        auto bit = stack.base_bind_to_slot.find(*it); if (bit == stack.base_bind_to_slot.end()) return false;
        wspecs.push_back(stack.base_specs[bit->second]); wbinds.push_back(stack.base_bindings[bit->second]);
    }

    StoreScanFilterState fs;
    if (!EvalStoreScanFilterToLazyMaskOrIds(state, stack, fs)) return false;
    if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable wbase, wtbl;
    if (!MaterializeStoreWorkBase(state, stack, fs, wspecs, wbinds, false, "TryExecuteOrderedDistinctOnOverStoreScan:compact_mask", wbase)) return false;
    bool emp = false;
    if (!EvalOrdDistWorkWithRetry(state, wbase, ik_ptrs, io_ptrs, fs.use_lazy_filter_mask,
                                  [&](bool &eo) -> bool {
                                      if (!MaterializeStoreWorkBase(state, stack, fs, wspecs, wbinds, true, "TryExecuteOrderedDistinctOnOverStoreScan:compact_mask", wbase)) return false;
                                      eo = fs.empty_result; return true;
                                  }, wtbl, emp)) return false;
    if (emp) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }

    std::vector<const Expression *> kp; for (size_t k = 0u; k < node.expressions.size(); ++k) kp.push_back(node.expressions[k].get());
    const uint64_t ndv = EstimateKeyExprsNdv(state, node.children[0].get(), kp, fs.eff_rows, node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL);
    DeviceBuffer d_win; uint64_t og = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, wtbl, ikeys.size(), eoc, edesc, enf, ndv, d_win, og)) return false;
    if (og == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceBuffer d_base; const int32_t *rptr = d_win.As<int32_t>(); const DeviceBuffer *rbuf = &d_win;
    if (fs.has_sel && !fs.use_lazy_filter_mask) {
        MapLocalRowIdsThroughSelection(state, fs.d_surv_ids, fs.surviving, d_win, og, d_base, "TryExecuteOrderedDistinctOnOverStoreScan:map_win_rids");
        rptr = d_base.As<int32_t>(); rbuf = &d_base;
    }
    return LateMaterializeStoreRowsAndReplayProjs(state, stack, fs, rptr, rbuf, og, node.output_types, node.output_bindings,
                                                  "TryExecuteOrderedDistinctOnOverStoreScan:host_direct_d2h", out_table);
}
#endif

bool TryExecuteOrderedDistinctOnAsArgMinMax(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, DeviceTable &out_table) {
    OrderedDistinctAnalysis an; if (!AnalyzeOrderedDistinctNode(state, node, an)) return false;
    if (input.row_count == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    if (input.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (input.has_filter_bitmask) {
        bool pc = false;
        for (size_t k = 0u; !pc && k < node.expressions.size(); ++k) if (node.expressions[k] && ExprContainsErrorFunction(*node.expressions[k])) pc = true;
        for (size_t o = 0u; !pc && o < an.non_key_count; ++o) if (ExprContainsErrorFunction(*node.orders[an.non_key_order_idx[o]].expression)) pc = true;
        if (pc) { EnsureCompactedOnGpu(input, state.device_id); if (input.row_count == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; } }
    }
    std::vector<const Expression *> kp, op;
    for (size_t k = 0u; k < node.expressions.size(); ++k) kp.push_back(node.expressions[k].get());
    for (size_t o = 0u; o < an.non_key_count; ++o) op.push_back(node.orders[an.non_key_order_idx[o]].expression.get());
    DeviceTable wtbl; bool emp = false;
    if (!EvalOrdDistWorkWithRetry(state, input, kp, op, input.has_filter_bitmask,
                                  [&](bool &eo) -> bool { EnsureCompactedOnGpu(input, state.device_id); eo = (input.row_count == 0ULL); return true; },
                                  wtbl, emp)) return false;
    if (emp) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }

    uint64_t eff = input.row_count;
    if (input.has_filter_bitmask) {
        if (input.has_filter_surviving_count && input.filter_surviving_count <= input.row_count) eff = input.filter_surviving_count;
        else if (input.row_count >= 65536ULL && !input.filter_bitmask.Empty()) {
            uint64_t pop = 0ULL; if (TryCountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, pop)) eff = std::min<uint64_t>(pop, input.row_count);
        }
    }
    if (eff == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    const uint64_t ndv = EstimateKeyExprsNdv(state, node.children[0].get(), kp, eff, node.has_estimated_cardinality ? node.estimated_cardinality : 0ULL);
    DeviceBuffer d_win; uint64_t og = 0ULL;
    if (!SelectOrderedDistinctWinRowIdsMulti(state, wtbl, node.expressions.size(), an.non_key_count, an.is_desc, an.nulls_first, ndv, d_win, og)) return false;
    if (og == 0ULL) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable out = GatherTable(input, d_win.As<int32_t>(), og, false, state.device_id);
    out.bindings = node.output_bindings; out_table = std::move(out); return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
