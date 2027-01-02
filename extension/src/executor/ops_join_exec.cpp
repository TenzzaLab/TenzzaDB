// SPDX-License-Identifier: Apache-2.0
// Thin cross-TU core join forwarder into `GpuJoinProbeOp`, post-filter non-inner
// join completion helpers, and StageIR ProbeBrick star/chain join-agg fusion.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO TLS; ZERO SC-07/SC-08/SC-19a/SC-19b hits.

#include "executor/ops_internal.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "abi/column_bridge.hpp"
#include "abi/explain_analyze.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/column_type.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/gpu_cost_model.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;

namespace ops_detail {

void SetJoinInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t rtype, int64_t imm_i64) {
    std::memset(&ins, 0, sizeof(ins)); ins.opcode = opcode; ins.dst_reg = dst; ins.src0_reg = s0; ins.src1_reg = s1;
    ins.src2_reg = s2; ins.result_type = rtype; ins.imm_i64 = imm_i64;
}
void AppendProjectedClonedCols(const DeviceTable &src, const vector<idx_t> &pm, int32_t, DeviceTable &dst) {
    const size_t n = pm.empty() ? src.columns.size() : pm.size();
    for (size_t i = 0u; i < n; ++i) dst.columns.push_back(ShareColumn(src.columns[pm.empty() ? i : pm[i]]));
}
bool CollectJoinColRefBindings(const Expression &expr, std::unordered_set<uint64_t> &bindings_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) return false;
        bindings_out.insert(PackBindingKey(cr.binding)); return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) return false;
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { if (ok && !CollectJoinColRefBindings(ch, bindings_out)) ok = false; });
    return ok;
}
} // namespace ops_detail

namespace {

DeviceColumn EvalUnaryExprOnGpu(ExecRuntimeState &st, uint8_t op, const DeviceColumn &col, uint8_t odt, const LogicalType &olt) {
    TenzzaExprProgramDesc p{}; p.num_instructions = 2u; p.output_reg = 1u; p.output_dtype = odt; p.num_inputs = 1u; p.max_live_regs = 2u;
    if (col.dtype == TENZZA_DTYPE_I128) p.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, static_cast<uint8_t>(col.dtype));
    SetJoinInstr(p.instructions[1], op, 1u, 0u, 0u, 0u, odt);
    std::vector<const DeviceColumn *> ins(1u, &col); return RunCompiledProgramOnGpu(st, p, ins, olt);
}
DeviceColumn EvalBoolNotOnGpu(ExecRuntimeState &st, const DeviceColumn &b) { return EvalUnaryExprOnGpu(st, TENZZA_EOP_NOT, b, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN); }
DeviceColumn EvalBoolBinOpOnGpu(ExecRuntimeState &st, uint8_t op, const DeviceColumn &a, const DeviceColumn &b) {
    TenzzaExprProgramDesc p{}; p.num_instructions = 3u; p.output_reg = 2u; p.output_dtype = TENZZA_DTYPE_BOOL; p.num_inputs = 2u; p.max_live_regs = 3u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(p.instructions[2], op, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(2u); ins[0] = &a; ins[1] = &b; return RunCompiledProgramOnGpu(st, p, ins, LogicalType::BOOLEAN);
}
DeviceColumn EvalIsNullBoolOnGpu(ExecRuntimeState &st, const DeviceColumn &col) {
    DeviceColumn s = ShareColumn(col);
    if (!s.IsNativeNested() && (s.IsStoreRef() || s.IsTransientDict())) EnsureFlatOnGpu(s, st.device_id);
    if (!s.has_nulls || !s.ValidBitsPtr()) return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, s.row_count, st.device_id);
    return EvalUnaryExprOnGpu(st, TENZZA_EOP_IS_NULL, s, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
DeviceColumn BuildPresenceFlagsOnGpu(ExecRuntimeState &st, const int32_t *ids, uint64_t cnt, uint64_t nr) {
    if (!nr) return AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, false, st.device_id);
    if (!cnt || !ids) return MakeConstantColumnOnGpu(Value::BOOLEAN(false), LogicalType::BOOLEAN, nr, st.device_id);
    DeviceColumn ones = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, cnt, st.device_id), out_f;
    if (TryScatterBoolMaskOnGpu(ones, reinterpret_cast<const uint32_t *>(ids), cnt, nr, st.device_id, out_f)) { st.RecordKernelLaunch(1ULL); return out_f; }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn h = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, nr, 0ULL, false, st.device_id);
    CheckPrimStatus(papi.device_memset(h.data.Data(), 0, nr * sizeof(uint32_t), st.device_id), "JoinPostFilter:zero_presence_hist");
    TenzzaColumnView hv = h.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(reinterpret_cast<const uint32_t *>(ids), nullptr, cnt, static_cast<uint32_t>(nr), &hv, st.device_id), "JoinPostFilter:presence_hist");
    st.RecordKernelLaunch(1ULL);
    return EvalColConstOpOnGpu(st, h, TENZZA_EOP_GREATER_THAN, 0LL, TENZZA_DTYPE_U32, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
void SelectRowsByBoolAndMaskOnGpu(ExecRuntimeState &st, const DeviceColumn &fb, bool inv, const uint64_t *opt_m, uint64_t nr, DeviceBuffer &d_out, uint64_t &ocnt) {
    ocnt = 0ULL; if (!nr) return;
    DeviceColumn eff = inv ? EvalBoolNotOnGpu(st, fb) : ShareColumn(fb); EnsureFlatOnGpu(eff, st.device_id);
    d_out.Allocate(nr * sizeof(int32_t), st.device_id);
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(eff.data.As<uint8_t>(), opt_m, nr, d_out.As<uint32_t>(), &ocnt, st.device_id), "JoinPostFilter:select_rows");
    st.RecordKernelLaunch(1ULL);
}
DeviceBuffer ConcatTwoI32BuffersOnGpu(ExecRuntimeState &st, const DeviceBuffer &a, uint64_t na, const DeviceBuffer &b, uint64_t nb) {
    if (!na) return nb ? b.Share() : DeviceBuffer(); else if (!nb) return a.Share();
    DeviceBuffer out((na + nb) * sizeof(int32_t), st.device_id); TenzzaColumnView lv{}, rv{}, dv{};
    lv.d_data = a.Data(); lv.row_count = na; lv.dtype = TENZZA_DTYPE_I32; lv.storage_kind = TENZZA_STORAGE_FLAT;
    rv.d_data = b.Data(); rv.row_count = nb; rv.dtype = TENZZA_DTYPE_I32; rv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = out.Data(); dv.row_count = na + nb; dv.dtype = TENZZA_DTYPE_I32; dv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL, &dv, st.device_id), "JoinPostFilter:cat_i32");
    st.RecordKernelLaunch(1ULL); return out;
}
void RemapSideOverrideIds(ExecRuntimeState &st, const DeviceTable *ot, const DeviceBuffer *oids, uint64_t crows, bool skip_eu, bool allow_n,
                          const DeviceTable *&et, DeviceBuffer &mb, const int32_t *&eids, uint64_t cnt) {
    if (!ot || !oids) return; else et = ot;
    if (skip_eu && !crows) return;
    mb = MapCompactedJoinRowIdsOnGpu(st, *oids, crows, eids, cnt, allow_n); eids = mb.As<int32_t>();
}
void GatherFilteredBindingsIntoTable(const DeviceTable &src, const int32_t *ids, uint64_t n, bool hb,
                                     const std::unordered_set<uint64_t> &used, int32_t dev, DeviceTable &dst) {
    for (size_t c = 0u; c < src.columns.size(); ++c)
        if (!hb || (c < src.bindings.size() && used.count(PackBindingKey(src.bindings[c])))) {
            dst.bindings.push_back(src.bindings[c]); dst.columns.push_back(GatherColumn(src.columns[c], ids, n, false, dev));
        }
}
void MarkNullKeyCandidatesOnGpu(ExecRuntimeState &st, const ExecNode &node, const DeviceTable &lt, const DeviceTable &rt,
                                const std::vector<DeviceColumn> &epk, const std::vector<DeviceColumn> &ebk,
                                const std::vector<TenzzaJoinKeySpec> &ks, const LateProbePayloadOverride *lo,
                                const DeviceColumn &ht, DeviceColumn &hn) {
    const uint64_t lr = lt.row_count, rr = rt.row_count; if (!lr || !rr || ks.empty()) return;
    bool any_p = false, any_b = false; DeviceColumn p_null, b_null;
    for (size_t k = 0u; k < ks.size(); ++k) {
        if (ks[k].is_not_distinct_from) continue;
        if (k < epk.size() && epk[k].has_nulls) { DeviceColumn kn = EvalIsNullBoolOnGpu(st, epk[k]); p_null = any_p ? EvalBoolBinOpOnGpu(st, TENZZA_EOP_OR, p_null, kn) : std::move(kn); any_p = true; }
        if (k < ebk.size() && ebk[k].has_nulls) { DeviceColumn kn = EvalIsNullBoolOnGpu(st, ebk[k]); b_null = any_b ? EvalBoolBinOpOnGpu(st, TENZZA_EOP_OR, b_null, kn) : std::move(kn); any_b = true; }
    }
    if (!any_p && !any_b) return;
    unique_ptr<BoundConjunctionExpression> fc = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (size_t k = 0u; k < node.join_conditions.size(); ++k)
        fc->children.push_back(make_uniq<BoundComparisonExpression>(node.join_conditions[k].comparison, node.join_conditions[k].left->Copy(), node.join_conditions[k].right->Copy()));
    fc->children.push_back(node.join_predicate->Copy()); std::unordered_set<uint64_t> cu;
    const bool hb = CollectJoinColRefBindings(*fc, cu);
    const uint64_t *lfm = lt.has_filter_bitmask ? lt.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceColumn unres = EvalBoolNotOnGpu(st, EvalBoolBinOpOnGpu(st, TENZZA_EOP_OR, ht, hn));
    auto eval_grid = [&](const int32_t *d_ps, uint64_t np, const int32_t *d_bs, uint64_t nb) {
        if (!np || !nb) return;
        const uint64_t cp = std::max<uint64_t>(1ULL, 2097152ULL / nb); const PrimitivesApiTable &papi = GetPrimitivesApi();
        for (uint64_t po = 0ULL; po < np; po += cp) {
            CheckQueryCancelled(st.exec_ctx.client); const uint64_t cur_p = std::min<uint64_t>(cp, np - po), pairs = cur_p * nb;
            DeviceColumn seq = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, pairs, 0ULL, false, st.device_id);
            seq.data = MakeArangeI32OnGpu(0LL, pairs, st.device_id);
            DeviceColumn lp = EvalColConstOpOnGpu(st, seq, TENZZA_EOP_INT_DIV, static_cast<int64_t>(nb), TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, LogicalType::INTEGER);
            DeviceColumn lb = EvalColConstOpOnGpu(st, seq, TENZZA_EOP_MOD, static_cast<int64_t>(nb), TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, LogicalType::INTEGER);
            if (po) lp = EvalColConstOpOnGpu(st, lp, TENZZA_EOP_ADD, static_cast<int64_t>(po), TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, LogicalType::INTEGER);
            DeviceBuffer pp = GatherI32BufferOnGpu(st, d_ps, np, lp.data.As<int32_t>(), pairs), pb;
            const int32_t *bp = lb.data.As<int32_t>(); if (d_bs) { pb = GatherI32BufferOnGpu(st, d_bs, nb, bp, pairs); bp = pb.As<int32_t>(); }
            const DeviceTable *el = &lt, *er = &rt; const int32_t *ep = pp.As<int32_t>(), *eb = bp; DeviceBuffer ml, mr;
            if (lo) { RemapSideOverrideIds(st, lo->orig_lhs, lo->d_lhs_orig_ids, lo->lhs_compacted_rows, false, false, el, ml, ep, pairs); RemapSideOverrideIds(st, lo->orig_rhs, lo->d_rhs_orig_ids, lo->rhs_compacted_rows, false, false, er, mr, eb, pairs); }
            DeviceTable pt; pt.row_count = pairs; pt.device_id = st.device_id;
            GatherFilteredBindingsIntoTable(*el, ep, pairs, hb, cu, st.device_id, pt); GatherFilteredBindingsIntoTable(*er, eb, pairs, hb, cu, st.device_id, pt);
            DeviceColumn cn = EvalIsNullBoolOnGpu(st, EvaluateExprOnGpu(st, pt, *fc, ExprLoweringSite::PROJECTION)); EnsureFlatOnGpu(cn, st.device_id);
            DeviceBuffer ds(pairs * sizeof(uint32_t), st.device_id); uint64_t nh = 0ULL;
            CheckPrimStatus(papi.select_nonzero(cn.data.As<uint8_t>(), nullptr, pairs, ds.As<uint32_t>(), &nh, st.device_id), "JoinPostFilter:mark_null_key_select");
            st.RecordKernelLaunch(1ULL);
            if (nh) { DeviceBuffer hp = GatherI32BufferOnGpu(st, pp.As<int32_t>(), pairs, ds.As<int32_t>(), nh); hn = EvalBoolBinOpOnGpu(st, TENZZA_EOP_OR, hn, BuildPresenceFlagsOnGpu(st, hp.As<int32_t>(), nh, lr)); }
        }
    };
    if (any_p) { DeviceBuffer d_pn; uint64_t npn = 0ULL; SelectRowsByBoolAndMaskOnGpu(st, EvalBoolBinOpOnGpu(st, TENZZA_EOP_AND, unres, p_null), false, lfm, lr, d_pn, npn); eval_grid(d_pn.As<int32_t>(), npn, nullptr, rr); }
    if (any_b) {
        DeviceBuffer d_bn; uint64_t nbn = 0ULL; SelectRowsByBoolAndMaskOnGpu(st, b_null, false, nullptr, rr, d_bn, nbn);
        if (nbn) {
            DeviceColumn unn = any_p ? EvalBoolBinOpOnGpu(st, TENZZA_EOP_AND, unres, EvalBoolNotOnGpu(st, p_null)) : ShareColumn(unres);
            DeviceBuffer d_pnn; uint64_t npnn = 0ULL; SelectRowsByBoolAndMaskOnGpu(st, unn, false, lfm, lr, d_pnn, npnn); eval_grid(d_pnn.As<int32_t>(), npnn, d_bn.As<int32_t>(), nbn);
        }
    }
}
} // namespace

namespace join_sink_detail {
DeviceColumn EvalColConstOpOnGpu(ExecRuntimeState &st, const DeviceColumn &col, uint8_t op, int64_t imm, uint8_t cdt, uint8_t odt, const LogicalType &olt) {
    TenzzaExprProgramDesc p{}; p.num_instructions = 3u; p.output_reg = 2u; p.output_dtype = odt; p.num_inputs = 1u; p.max_live_regs = 3u;
    SetJoinInstr(p.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, static_cast<uint8_t>(col.dtype));
    SetJoinInstr(p.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, cdt, imm);
    SetJoinInstr(p.instructions[2], op, 2u, 0u, 1u, 0u, odt); std::vector<const DeviceColumn *> ins(1u, &col);
    return RunCompiledProgramOnGpu(st, p, ins, olt);
}
DeviceBuffer GatherI32BufferOnGpu(ExecRuntimeState &st, const int32_t *d_src, uint64_t sr, const int32_t *d_sel, uint64_t nr) {
    DeviceBuffer out; if (!nr) return out;
    out.Allocate(nr * sizeof(int32_t), st.device_id); TenzzaColumnView sv{}, dv{};
    sv.d_data = const_cast<void *>(static_cast<const void *>(d_src)); sv.row_count = sr; sv.dtype = TENZZA_DTYPE_I32; sv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = out.Data(); dv.row_count = nr; dv.dtype = TENZZA_DTYPE_I32; dv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_sel, nr, 0u, &dv, st.device_id), "JoinPostFilter:gather_i32");
    st.RecordKernelLaunch(1ULL); return out;
}
void AppendProjectedGatheredCols(const DeviceTable &src, const vector<idx_t> &pm, const int32_t *ids, uint64_t nr, bool an, int32_t dev, DeviceTable &dst) {
    DeviceTable part = GatherTableProjected(src, pm, nullptr, ids, nr, an, dev, false);
    dst.columns.reserve(dst.columns.size() + part.columns.size());
    for (size_t i = 0u; i < part.columns.size(); ++i) dst.columns.push_back(std::move(part.columns[i]));
    if (part.lineage) {
        if (!dst.lineage) dst.lineage = std::move(part.lineage);
        else {
            for (size_t i = 0u; i < part.lineage->frames.size(); ++i)
                dst.lineage->frames.push_back(std::move(part.lineage->frames[i]));
        }
    }
}
DeviceBuffer MapCompactedJoinRowIdsOnGpu(ExecRuntimeState &st, const DeviceBuffer &oids, uint64_t oc, const int32_t *mids, uint64_t mc, bool an) {
    DeviceBuffer dm; if (!mc) return dm;
    dm.Allocate(mc * sizeof(int32_t), st.device_id); TenzzaColumnView sv{}, dv{};
    sv.d_data = oids.Data(); sv.row_count = oc; sv.dtype = TENZZA_DTYPE_I32; sv.storage_kind = TENZZA_STORAGE_FLAT;
    dv.d_data = dm.Data(); dv.row_count = mc; dv.dtype = TENZZA_DTYPE_I32; dv.storage_kind = TENZZA_STORAGE_FLAT;
    DeviceBuffer dv_bits; if (an) { dv_bits.Allocate(BitmaskWordCount(mc) * sizeof(uint64_t), st.device_id); dv.d_valid_bits = dv_bits.As<uint64_t>(); dv.has_nulls = 1u; }
    CheckPrimStatus(GetPrimitivesApi().gather(&sv, mids, mc, an ? 1u : 0u, &dv, st.device_id), "ExecuteJoinNode:map_late_probe_ids");
    st.RecordKernelLaunch(1ULL); if (!an) return dm;
    DeviceColumn tmp; tmp.logical_type = LogicalType::INTEGER; tmp.dtype = TENZZA_DTYPE_I32; tmp.row_count = mc; tmp.has_nulls = true; tmp.device_id = st.device_id;
    tmp.data = std::move(dm); tmp.valid_bits = std::move(dv_bits);
    return std::move(EvalColConstOpOnGpu(st, tmp, TENZZA_EOP_COALESCE, -1LL, TENZZA_DTYPE_I32, TENZZA_DTYPE_I32, LogicalType::INTEGER).data);
}
namespace {
thread_local std::unordered_set<const ExecNode *> g_tl_eager_join_nodes;
thread_local bool g_tl_eager_join_active = false;

void CollectEagerMaterializeJoins(const ExecNode &node, bool has_downstream_row_prune,
                                  std::unordered_set<const ExecNode *> &eager_out) {
    switch (node.kind) {
    case ExecNodeKind::TOP_N:
    case ExecNodeKind::LIMIT:
    case ExecNodeKind::ORDER_BY:
    case ExecNodeKind::FILTER:
    case ExecNodeKind::WINDOW:
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (node.children[i]) CollectEagerMaterializeJoins(*node.children[i], true, eager_out);
        }
        return;
    case ExecNodeKind::AGGREGATE:
    case ExecNodeKind::DISTINCT:
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (node.children[i]) CollectEagerMaterializeJoins(*node.children[i], false, eager_out);
        }
        return;
    case ExecNodeKind::COMPARISON_JOIN:
    case ExecNodeKind::ANY_JOIN:
    case ExecNodeKind::CROSS_PRODUCT:
    case ExecNodeKind::DELIM_JOIN:
    case ExecNodeKind::ASOF_JOIN:
        if (!has_downstream_row_prune) eager_out.insert(&node);
        // Joins themselves filter/prune rows of their child subtrees, so child joins stay
        // deferred and let the outer join materialize carried payloads in one composed pass.
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (node.children[i]) CollectEagerMaterializeJoins(*node.children[i], true, eager_out);
        }
        return;
    default:
        for (size_t i = 0u; i < node.children.size(); ++i) {
            if (node.children[i]) CollectEagerMaterializeJoins(*node.children[i], has_downstream_row_prune, eager_out);
        }
        return;
    }
}
} // namespace

ScopedEagerJoinSetGuard::ScopedEagerJoinSetGuard(const ExecNode &root)
    : prev_(), prev_active_(g_tl_eager_join_active) {
    std::unordered_set<const ExecNode *> next;
    CollectEagerMaterializeJoins(root, true, next);
    prev_.swap(g_tl_eager_join_nodes);
    g_tl_eager_join_nodes.swap(next);
    g_tl_eager_join_active = true;
}

ScopedEagerJoinSetGuard::~ScopedEagerJoinSetGuard() noexcept {
    g_tl_eager_join_nodes = std::move(prev_);
    g_tl_eager_join_active = prev_active_;
}

bool ShouldEagerMaterializeJoinOutput(const ExecNode &node, const DeviceTable &ls, const vector<idx_t> &lpm,
                                      const DeviceTable *rs_opt, const vector<idx_t> &rpm,
                                      uint64_t out_rows, int32_t dev_id) {
    if (out_rows == 0ULL) return false;
    const bool agg_bound = g_tl_eager_join_active && (g_tl_eager_join_nodes.find(&node) != g_tl_eager_join_nodes.end());
    const size_t ln = lpm.empty() ? ls.columns.size() : lpm.size();
    const size_t rn = rs_opt ? (rpm.empty() ? rs_opt->columns.size() : rpm.size()) : 0u;
    const size_t total_cols = ln + rn;
    if (total_cols == 0u) return false;
    if (!agg_bound) {
        if (total_cols > 3u) return false;
    }
    uint64_t est_row_bytes = 0ULL;
    auto inspect_side = [&](const DeviceTable &t, const vector<idx_t> &pm, size_t n) -> bool {
        for (size_t i = 0u; i < n; ++i) {
            const idx_t idx = pm.empty() ? static_cast<idx_t>(i) : pm[i];
            if (idx >= t.columns.size()) return false;
            const DeviceColumn &col = t.columns[idx];
            if (col.IsNativeNested()) return false;
            if (col.IsDeferredLineage()) {
                if (!col.deferred_source || !col.deferred_source->base_table ||
                    col.deferred_col_idx >= col.deferred_source->base_table->columns.size()) {
                    return false;
                }
                if (col.deferred_source->base_table->columns[col.deferred_col_idx].IsNativeNested()) {
                    return false;
                }
            }
            if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                // Never eagerly unpack compressed StoreRef VARCHARs (VARCHAR_NATIVE_REF /
                // VARCHAR_DICT_REF) inside join assembly: preserve CanUseIndexedFlexStr(),
                // is_cnt_only, dict-ref, and agg_sink FlatVarcharOverflowException recovery.
                if (col.IsGpuColumnStoreRef()) return false;
                if (col.IsTransientDict()) {
                    // GatherBaseColumnEagerOnGpu preserves VARCHAR_DICT_TRANSIENT (u32 codes).
                    est_row_bytes += 4ULL;
                    continue;
                }
                const DeviceColumn *flat_src = nullptr;
                if (col.IsFlat()) {
                    flat_src = &col;
                } else if (col.IsDeferredLineage()) {
                    const DeviceColumn &base =
                        col.deferred_source->base_table->columns[col.deferred_col_idx];
                    if (base.IsGpuColumnStoreRef()) return false;
                    if (base.IsTransientDict()) {
                        est_row_bytes += 4ULL;
                        continue;
                    }
                    if (base.IsFlat()) flat_src = &base;
                }
                if (flat_src == nullptr || flat_src->row_count == 0ULL) return false;
                const uint64_t avg_len =
                    (flat_src->byte_count + flat_src->row_count - 1ULL) / flat_src->row_count;
                if (avg_len > (agg_bound ? 256ULL : 48ULL)) return false;
                if (avg_len > 0ULL && out_rows > (0xE0000000ULL / avg_len)) return false;
                est_row_bytes += avg_len + 8ULL;
            } else {
                const uint64_t eb = DTypeElementBytes(col.dtype);
                est_row_bytes += (eb > 0ULL ? eb : 8ULL);
            }
        }
        return true;
    };
    if (!inspect_side(ls, lpm, ln)) return false;
    if (rs_opt != nullptr && !inspect_side(*rs_opt, rpm, rn)) return false;
    if (!agg_bound && est_row_bytes > 48ULL) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(dev_id);
    if (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown) {
        if (est_row_bytes > 0ULL && out_rows > (hr / 4ULL) / est_row_bytes) return false;
    }
    return true;
}
DeviceTable AssembleJoinOutputWithLateMat(ExecRuntimeState &st, const ExecNode &node, JoinLateMatContext *lmo, const DeviceTable &ls, const DeviceTable &rs,
                                          const DeviceBuffer &lhs_ids_buf, const int32_t *li, const DeviceBuffer &rhs_ids_buf, const int32_t *ri, uint64_t on, bool ln, bool rn) {
    if (lmo != nullptr && lmo->target_join_node == &node && on > 0ULL) {
        lmo->captured = true; lmo->out_n = on; lmo->lhs_nullable = ln; lmo->rhs_nullable = rn;
        lmo->lhs_src = ShareTable(ls); lmo->rhs_src = ShareTable(rs);
        lmo->d_lhs_ids = (!lhs_ids_buf.Empty() && lhs_ids_buf.Data() == static_cast<const void *>(li)) ? lhs_ids_buf.Share() : DeviceBuffer();
        lmo->d_rhs_ids = (!rhs_ids_buf.Empty() && rhs_ids_buf.Data() == static_cast<const void *>(ri)) ? rhs_ids_buf.Share() : DeviceBuffer();
    }
    const bool eager_out =
        (lmo == nullptr) &&
        ShouldEagerMaterializeJoinOutput(node, ls, node.left_projection_map, &rs, node.right_projection_map, on, st.device_id);
    DeviceTable out; out.row_count = on; out.device_id = st.device_id; out.bindings = node.output_bindings;
    DeviceTable lpart = GatherTableProjected(ls, node.left_projection_map, lhs_ids_buf.Empty() ? nullptr : &lhs_ids_buf, li, on, ln, st.device_id, eager_out);
    DeviceTable rpart = GatherTableProjected(rs, node.right_projection_map, rhs_ids_buf.Empty() ? nullptr : &rhs_ids_buf, ri, on, rn, st.device_id, eager_out);
    out.columns.reserve(lpart.columns.size() + rpart.columns.size());
    for (size_t i = 0u; i < lpart.columns.size(); ++i) out.columns.push_back(std::move(lpart.columns[i]));
    for (size_t i = 0u; i < rpart.columns.size(); ++i) out.columns.push_back(std::move(rpart.columns[i]));
    if (lpart.lineage || rpart.lineage) {
        out.lineage.reset(new TableLineage());
        if (lpart.lineage) for (size_t i = 0u; i < lpart.lineage->frames.size(); ++i) out.lineage->frames.push_back(std::move(lpart.lineage->frames[i]));
        if (rpart.lineage) for (size_t i = 0u; i < rpart.lineage->frames.size(); ++i) out.lineage->frames.push_back(std::move(rpart.lineage->frames[i]));
    }
    return out;
}
DeviceTable FinishPostFilterNonInnerJoinOnGpu(ExecRuntimeState &st, const ExecNode &node, TenzzaJoinKind jk, bool flipped,
    const DeviceTable &lt, const DeviceTable &rt, const std::vector<DeviceColumn> &epk, const std::vector<DeviceColumn> &ebk,
    const std::vector<TenzzaJoinKeySpec> &ks, const LateProbePayloadOverride *lo, JoinLateMatContext *lmo,
    const DeviceBuffer &d_cp, const DeviceBuffer &d_cb, uint64_t cn) {
    const PrimitivesApiTable &papi = GetPrimitivesApi(); const DeviceTable &psrc = flipped ? rt : lt, &bsrc = flipped ? lt : rt;
    const uint64_t pr = psrc.row_count, br = bsrc.row_count;
    const uint64_t *pfm = psrc.has_filter_bitmask ? psrc.filter_bitmask.As<uint64_t>() : nullptr;
    DeviceBuffer d_tp, d_tb, d_np; uint64_t tn = 0ULL, nn = 0ULL;
    if (cn) {
        const DeviceTable *pl = &lt, *pr_t = &rt; const int32_t *clp = (flipped ? d_cb : d_cp).As<int32_t>(), *crp = (flipped ? d_cp : d_cb).As<int32_t>(); DeviceBuffer mpl, mpr;
        if (lo) { RemapSideOverrideIds(st, lo->orig_lhs, lo->d_lhs_orig_ids, lo->lhs_compacted_rows, false, false, pl, mpl, clp, cn); RemapSideOverrideIds(st, lo->orig_rhs, lo->d_rhs_orig_ids, lo->rhs_compacted_rows, false, false, pr_t, mpr, crp, cn); }
        std::unordered_set<uint64_t> pu; const bool hb = CollectJoinColRefBindings(*node.join_predicate, pu);
        DeviceTable comb; comb.row_count = cn; comb.device_id = st.device_id;
        GatherFilteredBindingsIntoTable(*pl, clp, cn, hb, pu, st.device_id, comb); GatherFilteredBindingsIntoTable(*pr_t, crp, cn, hb, pu, st.device_id, comb);
        DeviceColumn pred = EvaluateExprOnGpu(st, comb, *node.join_predicate, (jk == TENZZA_JOIN_MARK) ? ExprLoweringSite::PROJECTION : ExprLoweringSite::JOIN_RESIDUAL);
        if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(st, pred, LogicalType::BOOLEAN);
        if (pred.IsStoreRef() || pred.IsTransientDict()) EnsureFlatOnGpu(pred, st.device_id);
        DeviceBuffer dts(cn * sizeof(uint32_t), st.device_id);
        CheckPrimStatus(papi.select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, cn, dts.As<uint32_t>(), &tn, st.device_id), "JoinPostFilter:select_true");
        st.RecordKernelLaunch(1ULL);
        if (tn) { d_tp = GatherI32BufferOnGpu(st, d_cp.As<int32_t>(), cn, dts.As<int32_t>(), tn); d_tb = GatherI32BufferOnGpu(st, d_cb.As<int32_t>(), cn, dts.As<int32_t>(), tn); }
        if (jk == TENZZA_JOIN_MARK && pred.has_nulls && !pred.valid_bits.Empty()) {
            DeviceColumn pn = EvalIsNullBoolOnGpu(st, pred); EnsureFlatOnGpu(pn, st.device_id); DeviceBuffer dns(cn * sizeof(uint32_t), st.device_id);
            CheckPrimStatus(papi.select_nonzero(pn.data.As<uint8_t>(), nullptr, cn, dns.As<uint32_t>(), &nn, st.device_id), "JoinPostFilter:select_null");
            st.RecordKernelLaunch(1ULL); if (nn) d_np = GatherI32BufferOnGpu(st, d_cp.As<int32_t>(), cn, dns.As<int32_t>(), nn);
        }
    }
    if (jk == TENZZA_JOIN_MARK) {
        DeviceTable out; out.row_count = lt.row_count; out.device_id = st.device_id; out.bindings = node.output_bindings;
        AppendProjectedClonedCols(lt, node.left_projection_map, st.device_id, out); ShareFilterBitmaskMeta(lt, out);
        if (!lt.row_count) { out.columns.push_back(AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, st.device_id)); return out; }
        DeviceColumn ht = BuildPresenceFlagsOnGpu(st, d_tp.As<int32_t>(), tn, pr), hn = BuildPresenceFlagsOnGpu(st, d_np.As<int32_t>(), nn, pr);
        MarkNullKeyCandidatesOnGpu(st, node, lt, rt, epk, ebk, ks, lo, ht, hn);
        TenzzaExprProgramDesc mp{}; mp.num_instructions = 7u; mp.output_reg = 6u; mp.output_dtype = TENZZA_DTYPE_BOOL; mp.num_inputs = 2u; mp.max_live_regs = 7u;
        SetJoinInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 1LL);
        SetJoinInstr(mp.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0LL);
        SetJoinInstr(mp.instructions[4], TENZZA_EOP_CONSTANT, 4u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL, 0LL); mp.instructions[4].flags = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
        SetJoinInstr(mp.instructions[5], TENZZA_EOP_CASE_WHEN, 5u, 1u, 4u, 3u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[6], TENZZA_EOP_CASE_WHEN, 6u, 0u, 2u, 5u, TENZZA_DTYPE_BOOL);
        std::vector<const DeviceColumn *> mins(2u); mins[0] = &ht; mins[1] = &hn;
        out.columns.push_back(RunCompiledProgramOnGpu(st, mp, mins, LogicalType::BOOLEAN)); return out;
    }
    if (jk == TENZZA_JOIN_SEMI || jk == TENZZA_JOIN_ANTI) {
        DeviceColumn mp = BuildPresenceFlagsOnGpu(st, d_tp.As<int32_t>(), tn, pr); DeviceBuffer d_sp; uint64_t sn = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(st, mp, jk == TENZZA_JOIN_ANTI, pfm, pr, d_sp, sn);
        if (!sn) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, st.device_id);
        const DeviceTable *base = &(flipped ? rt : lt); const vector<idx_t> &pm = flipped ? node.right_projection_map : node.left_projection_map;
        const int32_t *sp_ids = d_sp.As<int32_t>(); DeviceBuffer dm;
        if (lo) RemapSideOverrideIds(st, flipped ? lo->orig_rhs : lo->orig_lhs, flipped ? lo->d_rhs_orig_ids : lo->d_lhs_orig_ids, flipped ? lo->rhs_compacted_rows : lo->lhs_compacted_rows, false, false, base, dm, sp_ids, sn);
        const DeviceBuffer &own = !dm.Empty() ? dm : d_sp;
        const bool eager_semi = (lmo == nullptr) &&
                                ShouldEagerMaterializeJoinOutput(node, *base, pm, nullptr, vector<idx_t>(), sn, st.device_id);
        DeviceTable out = GatherTableProjected(*base, pm, own.Empty() ? nullptr : &own, sp_ids, sn, false, st.device_id, eager_semi);
        out.bindings = node.output_bindings;
        return out;
    }
    if (jk == TENZZA_JOIN_SINGLE && tn) {
        DeviceColumn cnt = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, pr, 0ULL, false, st.device_id);
        CheckPrimStatus(papi.device_memset(cnt.data.Data(), 0, pr * sizeof(uint32_t), st.device_id), "JoinPostFilter:single_zero_cnt");
        TenzzaColumnView cv = cnt.MakeMutableView();
        CheckPrimStatus(papi.histogram_scatter(reinterpret_cast<const uint32_t *>(d_tp.Data()), nullptr, tn, static_cast<uint32_t>(pr), &cv, st.device_id), "JoinPostFilter:single_cnt");
        st.RecordKernelLaunch(1ULL);
        DeviceColumn tm = EvalColConstOpOnGpu(st, cnt, TENZZA_EOP_GREATER_THAN, 1LL, TENZZA_DTYPE_U32, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
        DeviceBuffer db(std::max<uint64_t>(1ULL, pr) * sizeof(uint32_t), st.device_id); uint64_t bn = 0ULL;
        CheckPrimStatus(papi.select_nonzero(tm.data.As<uint8_t>(), nullptr, pr, db.As<uint32_t>(), &bn, st.device_id), "JoinPostFilter:single_check");
        st.RecordKernelLaunch(1ULL); if (bn) throw InvalidInputException("More than one row returned by a subquery used as an expression");
    }
    const bool ul = (jk == TENZZA_JOIN_LEFT || jk == TENZZA_JOIN_FULL || jk == TENZZA_JOIN_SINGLE), ur = (jk == TENZZA_JOIN_RIGHT || jk == TENZZA_JOIN_FULL);
    DeviceBuffer dfl = tn ? d_tp.Share() : DeviceBuffer(), dfr = tn ? d_tb.Share() : DeviceBuffer(); uint64_t fn = tn;
    auto app_unm = [&](const int32_t *mids, uint64_t sr, const uint64_t *fm, bool is_l) {
        if (!sr) return;
        DeviceColumn m = BuildPresenceFlagsOnGpu(st, mids, tn, sr); DeviceBuffer du; uint64_t un = 0ULL;
        SelectRowsByBoolAndMaskOnGpu(st, m, true, fm, sr, du, un); if (!un) return;
        DeviceColumn n1 = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, un, st.device_id);
        dfl = ConcatTwoI32BuffersOnGpu(st, dfl, fn, is_l ? du : n1.data, un); dfr = ConcatTwoI32BuffersOnGpu(st, dfr, fn, is_l ? n1.data : du, un); fn += un;
    };
    if (ul) app_unm(d_tp.As<int32_t>(), pr, pfm, true);
    if (ur) app_unm(d_tb.As<int32_t>(), br, nullptr, false);
    if (!fn) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, st.device_id);
    const DeviceTable *el = &lt, *er = &rt; DeviceBuffer dml, dmr; const int32_t *eli = dfl.As<int32_t>(), *eri = dfr.As<int32_t>();
    if (lo) { RemapSideOverrideIds(st, lo->orig_lhs, lo->d_lhs_orig_ids, lo->lhs_compacted_rows, ur, ur, el, dml, eli, fn); RemapSideOverrideIds(st, lo->orig_rhs, lo->d_rhs_orig_ids, lo->rhs_compacted_rows, ul, ul, er, dmr, eri, fn); }
    return AssembleJoinOutputWithLateMat(st, node, lmo, *el, *er, !dml.Empty() ? dml : dfl, eli, !dmr.Empty() ? dmr : dfr, eri, fn, ur, ul);
}

bool ExecuteStarJoinAggStageProbe(ExecRuntimeState &state, const ExecNode &root_node, AqeRuntimeDriver *aqe_opt, DeviceTable &out_table,
                                  uint64_t &obs_brows_out, uint64_t &obs_orows_out) {
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !state.forced_variant.empty()) return false;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.library_loaded || (!api.join_partitioned_zeromat_eval && !api.join_chained_probe)) return false;
    const ExecNode *cur = &root_node, *top_sort = nullptr;
    if ((cur->kind == ExecNodeKind::ORDER_BY || cur->kind == ExecNodeKind::TOP_N) && cur->children.size() == 1u && cur->children[0]) { top_sort = cur; cur = cur->children[0].get(); }
    std::vector<const ExecNode *> outer_projs;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && outer_projs.size() < 2u && cur->children.size() == 1u && cur->children[0] && !cur->is_scalar_subquery_error_guard) { outer_projs.push_back(cur); cur = cur->children[0].get(); }
    if (!cur || cur->kind != ExecNodeKind::AGGREGATE || cur->children.size() != 1u || !cur->children[0]) return false;
    const ExecNode &agg = *cur; const size_t nk = agg.groups.size(), na = agg.expressions.size();
    if (IsJoinTier1Base(state, &agg.phys_plan) || (top_sort && IsJoinTier1Base(state, &top_sort->phys_plan)) || agg.has_grouping_sets || agg.has_extended_aggs ||
        agg.has_agg_filters || !agg.grouping_functions.empty() || agg.grouping_sets.size() > 1u || nk > 8u || !na || na > (nk ? 8u : 16u) ||
        agg.output_bindings.size() != nk + na || agg.output_types.size() != nk + na) return false;
    std::vector<const ExecNode *> pprojs, pbf; const ExecNode *pjf = nullptr, *probe_node = nullptr;
    std::vector<ast_analysis::StarJoinStageInfo> stages;
    if (!ast_analysis::WalkStarJoinChain(state.exec_ctx.client, agg, pprojs, pbf, pjf, stages, probe_node) || pjf) return false;
    const size_t P = stages.size();
    if (!P || P > 6u || !probe_node || (P == 1u ? !api.join_partitioned_zeromat_eval : !api.join_chained_probe)) return false;
    if (P == 1u && (stages[0].join_kind == TENZZA_JOIN_SEMI ||
                    (stages[0].join_kind == TENZZA_JOIN_INNER &&
                     stages[0].join_node->phys_plan.join_dispatch == JoinDispatchKind::SipHash))) {
        const ExecNode *pscan = probe_node;
        for (int hop = 0; hop < 8 && pscan != nullptr &&
                          (pscan->kind == ExecNodeKind::PROJECTION || pscan->kind == ExecNodeKind::FILTER) &&
                          pscan->children.size() == 1u; ++hop) {
            pscan = pscan->children[0].get();
        }
        if (pscan != nullptr && pscan->kind == ExecNodeKind::SEQ_SCAN) {
            std::shared_ptr<TzdbTableHandle> ptz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, *pscan);
            if (ptz && ptz->rg_count() >= 2u) return false;
        }
    }
    for (size_t s = 0u; s < P; ++s) {
        const ExecNode &jn = *stages[s].join_node;
        if (IsJoinTier1Base(state, &jn.phys_plan) ||
            jn.phys_plan.join_dispatch == JoinDispatchKind::PartitionedHash ||
            jn.join_conditions.size() != 1u ||
            (jn.join_conditions[0].comparison != ExpressionType::COMPARE_EQUAL &&
             jn.join_conditions[0].comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) ||
            (P > 1u && stages[s].join_kind == TENZZA_JOIN_MARK)) return false;
        const LogicalType &kt = jn.join_conditions[0].left->return_type;
        if ((kt.id() != LogicalTypeId::VARCHAR && !ResolveColumnType(kt).InlineFixed64()) ||
            !ast_analysis::StarKeyInput(*jn.join_conditions[0].left, false) || !ast_analysis::StarKeyInput(*jn.join_conditions[0].right, false)) return false;
    }
    std::vector<ast_analysis::StarAggItemInfo> aitems;
    if (!ast_analysis::ParseStarAggItems(agg, pprojs, aitems) || aitems.size() != na) return false;
    const ExecNode &top_jn = *stages.back().join_node;
    for (size_t a = 0u; a < na; ++a) {
        if (aitems[a].decimal_post_scale != 0u) return false;
        if (aitems[a].has_value_expr && !ast_analysis::NormalizeBoundRefsToColRefs(aitems[a].value_expr, top_jn.output_types, top_jn.output_bindings)) return false;
    }
    std::vector<unique_ptr<Expression>> kexprs(nk); std::vector<TenzzaDType> kdtypes(nk, TENZZA_DTYPE_I64);
    for (size_t g = 0u; g < nk; ++g) {
        if (!agg.groups[g] || ExprContainsErrorFunction(*agg.groups[g])) return false;
        kexprs[g] = agg.groups[g]->Copy();
        for (size_t p = 0u; p < pprojs.size(); ++p) if (!ast_analysis::InlineSingleProjLayer(kexprs[g], *pprojs[p])) return false;
        if (!ast_analysis::NormalizeBoundRefsToColRefs(kexprs[g], top_jn.output_types, top_jn.output_bindings)) return false;
        CheckNonBinaryCollationOrThrow(*kexprs[g]);
        if (!TryMapLogicalTypeToBridgeDType(kexprs[g]->return_type, kdtypes[g]) ||
            kdtypes[g] == TENZZA_DTYPE_I128 || kdtypes[g] == TENZZA_DTYPE_VARCHAR ||
            !ast_analysis::CanLowerStarAggExpr(*kexprs[g], ExprLoweringSite::GROUP_BY_KEY)) return false;
    }
    std::unordered_set<uint64_t> avail_b, ref_b;
    for (const auto &b : probe_node->output_bindings) avail_b.insert(PackBindingKey(b));
    for (size_t s = 0u; s < P; ++s) for (const auto &b : stages[s].build_node->output_bindings) avail_b.insert(PackBindingKey(b));
    for (size_t g = 0u; g < nk; ++g) if (!CollectJoinColRefBindings(*kexprs[g], ref_b)) return false;
    for (size_t a = 0u; a < na; ++a) if (aitems[a].has_value_expr && !CollectJoinColRefBindings(*aitems[a].value_expr, ref_b)) return false;
    for (uint64_t bk : ref_b) if (!avail_b.count(bk)) return false;
    DeviceTable probe_tbl = ExecuteJoinChildNode(state, *probe_node); EnsureHostTableUploadedToGpu(state, probe_tbl);
    ScopedStoreRefPinGuard probe_pin(probe_tbl, nullptr);
    if (probe_tbl.has_filter_bitmask) EnsureCompactedOnGpu(probe_tbl, state.device_id);
    size_t orig_p_cols = probe_tbl.columns.size();
    std::vector<DeviceTable> btbls(P); std::vector<std::unique_ptr<ScopedStoreRefPinGuard>> bpins(P);
    std::vector<size_t> orig_b_cols(P, 0u); size_t b_eval_count = 0u; bool swapped_p1 = false;
    auto finish_standard = [&]() -> bool {
        if (swapped_p1) { std::swap(btbls[0], probe_tbl); stages[0].build_is_left = !stages[0].build_is_left; std::swap(orig_b_cols[0], orig_p_cols); swapped_p1 = false; }
        if (probe_tbl.columns.size() > orig_p_cols) probe_tbl.columns.resize(orig_p_cols);
        for (size_t s = 0u; s < b_eval_count; ++s) if (btbls[s].columns.size() > orig_b_cols[s]) btbls[s].columns.resize(orig_b_cols[s]);
        DeviceTable cur_tbl = std::move(probe_tbl); uint64_t fb_brows = 0ULL;
        for (size_t s = 0u; s < P; ++s) {
            if (s >= b_eval_count) {
                btbls[s] = ExecuteJoinChildNode(state, *stages[s].build_node); EnsureHostTableUploadedToGpu(state, btbls[s]);
                bpins[s].reset(new ScopedStoreRefPinGuard(btbls[s], nullptr));
                if (btbls[s].has_filter_bitmask) EnsureCompactedOnGpu(btbls[s], state.device_id);
            }
            if (cur_tbl.has_filter_bitmask) EnsureCompactedOnGpu(cur_tbl, state.device_id);
            fb_brows += btbls[s].row_count;
            const ExecNode &jn = *stages[s].join_node;
            ScopedGpuProfileNode jp(state.profiler, "COMPARISON_JOIN", jn);
            ScopedActivePlanGuard jg(state, &jn.phys_plan);
            JoinExecOptions jo; jo.aqe_driver_opt = aqe_opt;
            cur_tbl = stages[s].build_is_left
                ? GpuJoinProbeOp::ExecuteJoinOnTables(state, jn, btbls[s], cur_tbl, jo)
                : GpuJoinProbeOp::ExecuteJoinOnTables(state, jn, cur_tbl, btbls[s], jo);
            jp.SetRowsOut(EffectiveObservedRows(cur_tbl));
            bpins[s].reset(); btbls[s] = DeviceTable();
        }
        for (size_t p = pprojs.size(); p > 0u; --p) {
            ScopedGpuProfileNode pp(state.profiler, "PROJECTION", *pprojs[p - 1u]);
            ScopedActivePlanGuard pg(state, &pprojs[p - 1u]->phys_plan);
            cur_tbl = ExecuteProjectionNodeWithInput(state, *pprojs[p - 1u], std::move(cur_tbl));
            pp.SetRowsOut(EffectiveObservedRows(cur_tbl));
        }
        DeviceTable res;
        {
            ScopedGpuProfileNode ap(state.profiler, "AGGREGATE", agg);
            ScopedActivePlanGuard ag(state, agg.phys_plan.cost_selected ? &agg.phys_plan : nullptr);
            res = ExecuteAggregateNodeImpl(state, agg, nullptr, nullptr, &cur_tbl);
            ap.SetRowsOut(EffectiveObservedRows(res));
        }
        cur_tbl = DeviceTable();
        for (size_t p = outer_projs.size(); p > 0u; --p) {
            ScopedGpuProfileNode op(state.profiler, "PROJECTION", *outer_projs[p - 1u]);
            ScopedActivePlanGuard pg(state, &outer_projs[p - 1u]->phys_plan);
            res = ExecuteProjectionNodeWithInput(state, *outer_projs[p - 1u], std::move(res));
            op.SetRowsOut(EffectiveObservedRows(res));
        }
        if (top_sort) {
            ScopedGpuProfileNode sp(state.profiler, top_sort->kind == ExecNodeKind::TOP_N ? "TOP_N" : "ORDER_BY", *top_sort);
            res = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, *top_sort, std::move(res), &top_sort->phys_plan);
            sp.SetRowsOut(EffectiveObservedRows(res));
        }
        obs_brows_out = fb_brows; obs_orows_out = EffectiveObservedRows(res); out_table = std::move(res); return true;
    };
    if (probe_tbl.row_count >= static_cast<uint64_t>(INT32_MAX)) return finish_standard();
    if (P > 1u && probe_tbl.row_count > 0ULL && probe_tbl.row_count < 4096ULL) return finish_standard();
    uint64_t sum_br = 0ULL;
    bool empty_input = (probe_tbl.row_count == 0ULL);
    for (size_t s = 0u; s < P; ++s) {
        btbls[s] = ExecuteJoinChildNode(state, *stages[s].build_node); EnsureHostTableUploadedToGpu(state, btbls[s]);
        bpins[s].reset(new ScopedStoreRefPinGuard(btbls[s], nullptr));
        if (btbls[s].has_filter_bitmask) EnsureCompactedOnGpu(btbls[s], state.device_id);
        orig_b_cols[s] = btbls[s].columns.size(); b_eval_count = s + 1u;
        if (btbls[s].row_count > static_cast<uint64_t>(INT32_MAX)) return finish_standard();
        if (!btbls[s].row_count && (stages[s].join_kind == TENZZA_JOIN_INNER || stages[s].join_kind == TENZZA_JOIN_SEMI)) empty_input = true;
        sum_br += btbls[s].row_count;
    }
    auto rec_brk = [&](const ExecNode &bn, PipelineBreakerKind bk, uint64_t rows, uint64_t bytes) {
        if (!aqe_opt || !bn.est_stats.populated || !bn.est_stats.source_table_hash || !bn.est_stats.stage_fingerprint) return;
        PipelineBreaker br; br.breaker_id = br.producer_stage_id = bn.phys_plan.pipeline_stage_id; br.kind = bk; br.estimated_rows = rows; br.estimated_bytes = bytes; br.aqe_checkpoint_enabled = true;
        AqeBreakerObservation obs; obs.base.breaker_id = br.breaker_id; obs.base.actual_rows = rows; obs.base.actual_bytes = bytes; obs.actual_ndv = rows; obs.is_measured_actual = true;
        obs.table_hash = bn.est_stats.source_table_hash; obs.committed_epoch = bn.est_stats.source_committed_epoch; obs.stage_fingerprint = bn.est_stats.stage_fingerprint;
        AqeFallbackPolicy np; np.allow_hash_partition_fallback = np.allow_spill_to_host = np.allow_morsel_chunking = np.allow_tier1_downgrade = np.allow_side_swap = np.allow_runtime_sip = false; np.row_count_trigger = std::numeric_limits<uint64_t>::max();
        AqeReplanOutcome ao; (void)aqe_opt->EvaluateBreakerReplan(br, np, obs, ao);
    };
    if (empty_input) {
        obs_brows_out = sum_br;
        for (size_t s = 0u; s < P; ++s) rec_brk(*stages[s].join_node, PipelineBreakerKind::HashJoinBuild, btbls[s].row_count, btbls[s].row_count * static_cast<uint64_t>(EstimateObservedRowBytes(btbls[s])));
        state.RecordVariant("join.partitioned_zeromat", "hash_join_partitioned_zeromat");
        if (state.stats.executed_variants.size() > 1u) std::swap(state.stats.executed_variants.front(), state.stats.executed_variants.back());
        DeviceTable res;
        if (nk) res = MakeEmptyTableFromSchema(agg.output_types, agg.output_bindings, state.device_id);
        else {
            res.row_count = 1ULL; res.device_id = state.device_id; res.bindings = agg.output_bindings;
            for (size_t a = 0u; a < na; ++a) {
                const bool ic = (aitems[a].agg_op == TENZZA_AGG_OP_COUNT_STAR || aitems[a].agg_op == TENZZA_AGG_OP_COUNT || aitems[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT);
                res.columns.push_back(MakeConstantColumnOnGpu(ic ? Value::BIGINT(0).DefaultCastAs(aitems[a].return_type) : Value(aitems[a].return_type), aitems[a].return_type, 1ULL, state.device_id));
            }
        }
        rec_brk(agg, PipelineBreakerKind::HashAggregate, res.row_count, res.row_count * static_cast<uint64_t>((nk + na) * 16u));
        res = agg_sink_detail::ApplyProjChain(state, outer_projs, std::move(res));
        if (top_sort) res = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, *top_sort, std::move(res), &top_sort->phys_plan);
        obs_orows_out = EffectiveObservedRows(res); out_table = std::move(res); return true;
    }
    if (P == 1u && stages[0].join_kind == TENZZA_JOIN_INNER && btbls[0].row_count > probe_tbl.row_count) { std::swap(btbls[0], probe_tbl); stages[0].build_is_left = !stages[0].build_is_left; std::swap(orig_b_cols[0], orig_p_cols); swapped_p1 = true; sum_br = btbls[0].row_count; }
    if (probe_tbl.row_count < 4096ULL) return finish_standard();
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    for (size_t s = 0u; s < P; ++s) {
        if (ExceedsHardwareL2JoinBuildThreshold(hw, btbls[s].row_count, 1u)) return finish_standard();
    }
    if (ExceedsHardwareL2JoinBuildThreshold(hw, sum_br, 1u)) return finish_standard();
    if (nk > 0u) {
        const uint64_t l2 = (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : (4ULL << 20);
        const uint64_t l2_half = std::max<uint64_t>(1ULL, l2 / 2ULL);
        const uint64_t build_ht_bytes = (sum_br <= (UINT64_MAX / 40ULL)) ? (sum_br * 40ULL) : UINT64_MAX;
        if (build_ht_bytes > l2_half || sum_br >= probe_tbl.row_count) return finish_standard();
        std::unordered_map<uint64_t, size_t> build_stage_of;
        for (size_t s = 0u; s < P; ++s) {
            for (const auto &b : btbls[s].bindings) build_stage_of[PackBindingKey(b)] = s;
        }
        const ExecNode *probe_exec = swapped_p1 ? stages[0].build_node : probe_node;
        uint64_t verified_group_ub = 1ULL;
        bool verified_ok = true;
        for (size_t g = 0u; g < nk && verified_ok; ++g) {
            std::unordered_set<uint64_t> kb;
            if (!CollectJoinColRefBindings(*kexprs[g], kb) || kb.empty()) { verified_ok = false; break; }
            bool key_all_dim = true;
            std::unordered_set<size_t> key_dim_stages;
            for (uint64_t bk : kb) {
                auto it = build_stage_of.find(bk);
                if (it == build_stage_of.end()) { key_all_dim = false; break; }
                key_dim_stages.insert(it->second);
            }
            uint64_t ub_g = 0ULL;
            if (key_all_dim) {
                ub_g = 1ULL;
                for (size_t ds : key_dim_stages) {
                    const uint64_t dcap = btbls[ds].row_count + ((stages[ds].join_kind == TENZZA_JOIN_LEFT) ? 1ULL : 0ULL);
                    if (!dcap || ub_g > (16384ULL / dcap) + 1ULL) { ub_g = 16385ULL; break; }
                    ub_g *= dcap;
                }
            } else {
                std::vector<const Expression *> sk(1u, kexprs[g].get());
                ub_g = ops_detail::EstimateKeyExprsExactDomainUpperBound(state, probe_exec, sk, probe_tbl.row_count);
            }
            if (ub_g == 0ULL || ub_g > 16384ULL || verified_group_ub > (16384ULL / ub_g)) { verified_ok = false; break; }
            verified_group_ub *= ub_g;
        }
        if (!verified_ok || verified_group_ub == 0ULL || verified_group_ub > 16384ULL) return finish_standard();
        const uint32_t agg_slot_b = std::max<uint32_t>(8u, static_cast<uint32_t>(nk * 8u)) + static_cast<uint32_t>(na) * 16u;
        const uint64_t ht_slot_b = 48ULL + static_cast<uint64_t>(std::max<uint32_t>(32u, agg_slot_b));
        const uint64_t agg_ht_bytes = verified_group_ub * 2ULL * ht_slot_b;
        if (agg_ht_bytes > l2_half || ShouldUseL2RadixAgg(hw, verified_group_ub, static_cast<uint32_t>(ht_slot_b))) return finish_standard();
    }
    obs_brows_out = sum_br;
    auto flat_noncomp = [&](DeviceColumn &col) {
        if ((col.IsStoreRef() || col.IsTransientDict()) && !(col.IsDirectStoreRef() && col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF)) EnsureFlatOnGpu(col, state.device_id);
    };
    std::vector<uint32_t> bk_c(P, 0u), pk_ow(P, static_cast<uint32_t>(P)), pk_c(P, 0u);
    for (size_t s = 0u; s < P; ++s) {
        const ExecJoinCondSpec &c = stages[s].join_node->join_conditions[0];
        const auto *br = ast_analysis::StarKeyInput(*(stages[s].build_is_left ? c.left : c.right), false), *pr = ast_analysis::StarKeyInput(*(stages[s].build_is_left ? c.right : c.left), false);
        idx_t bi = 0u, pi = 0u; if (!br || !pr || !btbls[s].FindColumnByBinding(br->binding, bi)) return finish_standard();
        uint32_t ow = static_cast<uint32_t>(P);
        if (!probe_tbl.FindColumnByBinding(pr->binding, pi)) {
            bool f = false; for (size_t t = 0u; t < s && !f; ++t) if (btbls[t].FindColumnByBinding(pr->binding, pi)) { ow = static_cast<uint32_t>(t); f = true; }
            if (!f) return finish_standard();
        }
        DeviceColumn &bc = btbls[s].columns[bi], &pc = (ow == P) ? probe_tbl.columns[pi] : btbls[ow].columns[pi];
        if (bc.dtype == TENZZA_DTYPE_VARCHAR) {
            DeviceColumn ub, up;
            if (!BindSharedDictJoinKeyAsU32(state, bc, pc, TENZZA_JOIN_CMP_EQ, ub, up) &&
                !BindCrossTableDictRemapJoinKeyAsU32(state, bc, pc, TENZZA_JOIN_CMP_EQ, ub, up)) {
                return finish_standard();
            }
            bi = btbls[s].columns.size(); btbls[s].columns.push_back(std::move(ub));
            DeviceTable &pt = (ow == P) ? probe_tbl : btbls[ow]; pi = pt.columns.size(); pt.columns.push_back(std::move(up));
        } else { if (bc.dtype != pc.dtype || bc.dtype < TENZZA_DTYPE_I8 || bc.dtype > TENZZA_DTYPE_BOOL) return finish_standard(); flat_noncomp(bc); flat_noncomp(pc); }
        bk_c[s] = static_cast<uint32_t>(bi); pk_ow[s] = ow; pk_c[s] = static_cast<uint32_t>(pi);
    }
    auto prep_t = [&](DeviceTable &t, uint32_t boff, std::unordered_map<uint64_t, uint32_t> &cmap, std::vector<TenzzaColumnView> &vs, TenzzaTableDesc &td) -> bool {
        vs.clear(); vs.reserve(t.columns.size());
        for (size_t c = 0u; c < t.columns.size(); ++c) {
            const bool is_ref = (c < t.bindings.size() && ref_b.count(PackBindingKey(t.bindings[c])) != 0u);
            if (c < t.bindings.size()) cmap[PackBindingKey(t.bindings[c])] = boff + static_cast<uint32_t>(c);
            if (is_ref) { if (t.columns[c].IsNativeNested()) return false; flat_noncomp(t.columns[c]); vs.push_back(t.columns[c].MakeView()); }
            else { TenzzaColumnView v{}; if (!t.columns[c].IsNativeNested() && !t.columns[c].IsDeferredLineage()) v = t.columns[c].MakeViewAllowIndexed(); else v.row_count = t.row_count; vs.push_back(v); }
        }
        td = TenzzaTableDesc{}; td.num_cols = static_cast<uint32_t>(vs.size()); td.row_count = t.row_count; td.cols = vs.empty() ? nullptr : &vs[0]; return true;
    };
    std::vector<uint32_t> bbase(P + 1u, 0u); std::unordered_map<uint64_t, uint32_t> cmap;
    std::vector<std::vector<TenzzaColumnView>> bvs(P); std::vector<TenzzaTableDesc> bds(P);
    for (size_t s = 0u; s < P; ++s) { bbase[s + 1u] = bbase[s] + static_cast<uint32_t>(btbls[s].columns.size()); if (!prep_t(btbls[s], bbase[s], cmap, bvs[s], bds[s])) return finish_standard(); }
    std::vector<TenzzaColumnView> pvs; TenzzaTableDesc pdesc{}; if (!prep_t(probe_tbl, bbase[P], cmap, pvs, pdesc)) return finish_standard();
    const uint32_t pcols = static_cast<uint32_t>(probe_tbl.columns.size()), tot_cols = bbase[P] + pcols;
    std::vector<TenzzaAggKeySpec> akeys(nk); std::vector<LoweredExprProgram> kprogs(nk);
    for (size_t g = 0u; g < nk; ++g) {
        std::memset(&akeys[g], 0, sizeof(TenzzaAggKeySpec));
        if (kexprs[g]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            auto it = cmap.find(PackBindingKey(kexprs[g]->Cast<BoundColumnRefExpression>().binding)); if (it == cmap.end()) return finish_standard();
            akeys[g].col_idx = it->second;
        } else {
            if (!ast_analysis::LowerExprToCombinedMultiTableProg(*kexprs[g], cmap, tot_cols, ExprLoweringSite::GROUP_BY_KEY, kprogs[g])) return finish_standard();
            kprogs[g].program.flags &= ~static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS);
            akeys[g].is_expr = 1u; akeys[g].expr_program_or_null = &kprogs[g].program;
        }
    }
    std::vector<TenzzaAggSpec> aspecs(na); std::vector<LoweredExprProgram> aprogs(na);
    for (size_t a = 0u; a < na; ++a) {
        std::memset(&aspecs[a], 0, sizeof(TenzzaAggSpec)); aspecs[a].agg_op = aitems[a].agg_op;
        if (!aitems[a].has_value_expr) continue;
        if (aitems[a].value_expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            auto it = cmap.find(PackBindingKey(aitems[a].value_expr->Cast<BoundColumnRefExpression>().binding)); if (it == cmap.end()) return finish_standard();
            aspecs[a].value_col_idx = it->second;
        } else {
            if (!ast_analysis::LowerExprToCombinedMultiTableProg(*aitems[a].value_expr, cmap, tot_cols, ExprLoweringSite::AGG_INPUT, aprogs[a])) return finish_standard();
            aprogs[a].program.flags &= ~static_cast<uint32_t>(TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS);
            aspecs[a].has_expr_input = 1u; aspecs[a].expr_input_or_null = &aprogs[a].program;
        }
    }
    TenzzaAggPlanDesc aplan{}; aplan.num_keys = static_cast<uint32_t>(nk); aplan.num_aggs = static_cast<uint32_t>(na);
    aplan.keys = akeys.empty() ? nullptr : &akeys[0]; aplan.aggs = &aspecs[0]; aplan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t safe_jbudget = (live_hr == plan::MemoryBoundedPolicy::kHeadroomUnknown)
        ? 0ULL : ((live_hr > std::max<uint64_t>(16ULL << 20, live_hr / 8ULL))
                  ? (live_hr - std::max<uint64_t>(16ULL << 20, live_hr / 8ULL)) : 1ULL);
    std::vector<TenzzaJoinKeySpec> jkeys(P); std::vector<TenzzaJoinPlanDesc> jplans(P);
    for (size_t s = 0u; s < P; ++s) {
        std::memset(&jkeys[s], 0, sizeof(TenzzaJoinKeySpec)); std::memset(&jplans[s], 0, sizeof(TenzzaJoinPlanDesc));
        const uint8_t ndf = (stages[s].join_node->join_conditions[0].comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
        jkeys[s].build_col_idx = bk_c[s]; jkeys[s].cmp_op = TENZZA_JOIN_CMP_EQ; jkeys[s].is_not_distinct_from = ndf;
        jkeys[s].probe_col_idx = (pk_ow[s] == P) ? pk_c[s] : (pcols + bbase[pk_ow[s]] + pk_c[s]);
        jplans[s].join_kind = stages[s].join_kind; jplans[s].num_keys = 1u; jplans[s].keys = &jkeys[s]; jplans[s].is_not_distinct_from_mask = ndf; jplans[s].variant_hint = TENZZA_JOIN_VARIANT_AUTO; jplans[s].vram_budget_bytes = safe_jbudget;
        if (P > 1u && s + 1u == P) { jplans[s].enable_zero_mat_agg_sink = 1u; jplans[s].chained_agg_plan_or_null = &aplan; }
    }
    uint64_t cap = nk ? std::min<uint64_t>(std::max<uint64_t>(4096ULL, probe_tbl.row_count), 1048576ULL) : 1ULL, vb = 1ULL;
    bool any_vc = false; for (size_t g = 0u; g < nk; ++g) any_vc |= (kdtypes[g] == TENZZA_DTYPE_VARCHAR);
    for (size_t a = 0u; a < na; ++a) any_vc |= (aitems[a].kernel_out_dtype == TENZZA_DTYPE_VARCHAR);
    std::vector<DeviceColumn> okc, oac; std::vector<TenzzaColumnView> okv, oav; TenzzaAggResultDesc ares{}; bool ok_run = false;
    for (int att = 0; att < 8; ++att) {
        okc.clear(); okv.clear(); oac.clear(); oav.clear();
        const uint64_t vcap = any_vc ? std::min<uint64_t>(512ULL << 20, std::max<uint64_t>(64ULL, cap * 64ULL * vb)) : 0ULL;
        for (size_t g = 0u; g < nk; ++g) { okc.push_back(AllocateDeviceColumn(kexprs[g]->return_type, kdtypes[g], cap, kdtypes[g] == TENZZA_DTYPE_VARCHAR ? vcap : 0ULL, true, state.device_id)); okv.push_back(okc.back().MakeMutableView()); }
        for (size_t a = 0u; a < na; ++a) { oac.push_back(AllocateDeviceColumn(aitems[a].return_type, aitems[a].kernel_out_dtype, cap, aitems[a].kernel_out_dtype == TENZZA_DTYPE_VARCHAR ? vcap : 0ULL, true, state.device_id)); oav.push_back(oac.back().MakeMutableView()); }
        std::memset(&ares, 0, sizeof(ares)); ares.capacity_groups = cap; ares.out_key_cols = okv.empty() ? nullptr : &okv[0]; ares.out_agg_cols = &oav[0];
        int32_t rc = TENZZA_JOIN_ERR_UNSUPPORTED;
        if (P == 1u) rc = TryDispatchJoinPartitionedZeroMat(bds[0], pdesc, jplans[0], aplan, ares, state.device_id);
        else { TenzzaJoinResultDesc jr{}; jr.chained_agg_result_or_null = &ares; rc = api.join_chained_probe(&bds[0], static_cast<uint32_t>(P), &pdesc, &jplans[0], &jr, state.device_id); }
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc == TENZZA_JOIN_OK) { ok_run = true; break; }
        if ((rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && ares.out_num_groups == 0ULL && !any_vc && safe_jbudget > 0ULL) || rc == TENZZA_JOIN_ERR_DEVICE_ALLOC) {
            AqeRuntimeDriver::HandleJoinSkewVramBudgetExceeded(probe_tbl.row_count, safe_jbudget + 1ULL, live_hr, 0u, agg.phys_plan.pipeline_stage_id, state.profiler, aqe_opt);
        }
        if (rc == TENZZA_JOIN_ERR_BUFFER_TOO_SMALL && agg_sink_detail::HandleAggBufferTooSmall(ares.out_num_groups, std::max<uint64_t>(cap * 2ULL, probe_tbl.row_count), any_vc, vcap, false, cap, vb)) continue;
        return finish_standard();
    }
    if (!ok_run) return finish_standard();
    for (size_t s = 0u; s < P; ++s) {
        ScopedGpuProfileNode jp(state.profiler, "COMPARISON_JOIN", *stages[s].join_node);
        jp.SetRowsOut(probe_tbl.row_count);
        rec_brk(*stages[s].join_node, PipelineBreakerKind::HashJoinBuild, btbls[s].row_count, btbls[s].row_count * static_cast<uint64_t>(EstimateObservedRowBytes(btbls[s])));
    }
    const uint64_t on = ares.out_num_groups; DeviceTable res;
    {
        ScopedGpuProfileNode ap(state.profiler, "AGGREGATE", agg);
        state.RecordVariant("join.partitioned_zeromat", "hash_join_partitioned_zeromat");
        if (state.stats.executed_variants.size() > 1u) std::swap(state.stats.executed_variants.front(), state.stats.executed_variants.back());
        state.RecordKernelLaunch(1ULL);
        ap.SetRowsOut(on);
    }
    rec_brk(agg, PipelineBreakerKind::HashAggregate, on, on * static_cast<uint64_t>((nk + na) * 16u));
    if (!on) { res = MakeEmptyTableFromSchema(agg.output_types, agg.output_bindings, state.device_id); }
    else {
        agg_sink_detail::FinalizeOutColsBasic(okc, okv, on, state.device_id); agg_sink_detail::FinalizeOutColsBasic(oac, oav, on, state.device_id);
        res.row_count = on; res.device_id = state.device_id; res.bindings = agg.output_bindings; res.columns.reserve(nk + na);
        for (size_t g = 0u; g < nk; ++g) res.columns.push_back(std::move(okc[g]));
        for (size_t a = 0u; a < na; ++a) res.columns.push_back(agg_sink_detail::CastAggColToReturnType(state, std::move(oac[a]), aitems[a].return_type));
    }
    res = agg_sink_detail::ApplyProjChain(state, outer_projs, std::move(res));
    if (top_sort) res = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, *top_sort, std::move(res), &top_sort->phys_plan);
    obs_orows_out = EffectiveObservedRows(res); out_table = std::move(res); return true;
}
} // namespace join_sink_detail

void RecordExecutedJoinVariant(ExecRuntimeState &state, int32_t executed_variant) {
    const auto v = static_cast<TenzzaJoinVariant>(executed_variant); const char *id = JoinVariantToRegistryId(v);
    if (!*id) throw InternalException("[OWNER:EXECUTOR_EXEC] Native join returned an unknown physical variant");
    state.RecordVariant(id, JoinVariantToFamily(v));
}
DeviceTable ExecuteJoinOnTables(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs_table, const DeviceTable &rhs_table,
                                const LateProbePayloadOverride *late_override, const TenzzaJoinBloomFilterHandle *sip_bloom, bool sip_bloom_on_lhs) {
    JoinExecOptions opts; opts.late_override = late_override; opts.sip_bloom = sip_bloom; opts.sip_bloom_on_lhs = sip_bloom_on_lhs;
    return GpuJoinProbeOp::ExecuteJoinOnTables(state, node, lhs_table, rhs_table, opts);
}
} // namespace tenzza
} // namespace duckdb
