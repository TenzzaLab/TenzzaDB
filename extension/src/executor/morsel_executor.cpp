// SPDX-License-Identifier: Apache-2.0
// Thin RowGroup-aligned MorselPipeline coordinator backed by unified `GpuScanSource` and
// per-query `PipelineStreamContext` (`StreamRing`) (Slice S-4C2).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-08 violations; Tier-2 via PhysicalNodePlan.

#include "executor/morsel_executor.hpp"

#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/pipeline_executor.hpp"
#include "plan/func_alias_canonical.hpp"

#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace subtree_multi_agg_detail {
double DivI128ByU64ScaleToDoubleExact(uint64_t lo, int64_t hi, uint64_t cnt, uint8_t dec_scale);
}

using namespace ops_detail;

namespace {

static const size_t kRollingMergeBatchCount = 8u;

class ScopedMorselAggRecursionGuard {
public:
    explicit ScopedMorselAggRecursionGuard(ExecRuntimeState &s)
        : s_(s), prev_(s.use_morsel_pipeline), prev_dag_(s.dag_cte_cache) {
        s_.use_morsel_pipeline = false; s_.dag_cte_cache = nullptr;
    }
    ~ScopedMorselAggRecursionGuard() { s_.use_morsel_pipeline = prev_; s_.dag_cte_cache = prev_dag_; }
private:
    ScopedMorselAggRecursionGuard(const ScopedMorselAggRecursionGuard &) = delete;
    ScopedMorselAggRecursionGuard &operator=(const ScopedMorselAggRecursionGuard &) = delete;
    ExecRuntimeState &s_;
    bool prev_;
    DagCteCache *prev_dag_;
};

class ScopedAggStreamSyncFirstGuard {
public:
    explicit ScopedAggStreamSyncFirstGuard(PipelineStreamContext &c) : ctx_(c) {}
    ~ScopedAggStreamSyncFirstGuard() { ctx_.SyncAllNoThrow(); }
private:
    ScopedAggStreamSyncFirstGuard(const ScopedAggStreamSyncFirstGuard &) = delete;
    ScopedAggStreamSyncFirstGuard &operator=(const ScopedAggStreamSyncFirstGuard &) = delete;
    PipelineStreamContext &ctx_;
};

enum MorselAggDecompKind { MORSEL_AGG_COUNT = 0, MORSEL_AGG_SUM = 1, MORSEL_AGG_MIN = 2, MORSEL_AGG_MAX = 3, MORSEL_AGG_AVG = 4 };
struct MorselAggSpecInfo { MorselAggDecompKind kind; size_t col_a, col_b; uint8_t avg_mode, dec_scale; };

bool AnalyzeMorselDecomposableAggs(const ExecNode &agg_node, std::vector<MorselAggSpecInfo> &infos_out) {
    infos_out.clear();
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.has_extended_aggs ||
        agg_node.has_grouping_sets || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS) return false;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k] || agg_node.groups[k]->IsVolatile() || agg_node.groups[k]->HasSubquery()) return false;
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || (ba.order_bys && !ba.order_bys->orders.empty()) || ba.IsVolatile() || ba.HasSubquery()) return false;
        const std::string cname = CanonicalFuncName(ba);
        MorselAggSpecInfo info = {MORSEL_AGG_COUNT, 0u, 0u, 0u, 0u};
        if (cname == "count_star" || cname == "count") info.kind = MORSEL_AGG_COUNT;
        else if (cname == "sum" || cname == "sum_no_overflow") info.kind = MORSEL_AGG_SUM;
        else if (cname == "min") info.kind = MORSEL_AGG_MIN;
        else if (cname == "max") info.kind = MORSEL_AGG_MAX;
        else if (cname == "avg" && ba.children.size() == 1u && ba.children[0] && ba.return_type.id() == LogicalTypeId::DOUBLE) {
            info.kind = MORSEL_AGG_AVG;
            const LogicalType &it = ba.children[0]->return_type;
            if (it.id() == LogicalTypeId::DECIMAL) {
                info.dec_scale = DecimalType::GetScale(it);
                info.avg_mode = (DecimalType::GetWidth(it) <= 4u) ? 2u : 1u;
            } else if (it.IsIntegral() && it.id() != LogicalTypeId::UHUGEINT) {
                info.avg_mode = (it.id() == LogicalTypeId::SMALLINT) ? 2u : 1u;
            }
        } else return false;
        infos_out.push_back(info);
    }
    return true;
}

DeviceColumn ComputeAvgDivOnGpu(ExecRuntimeState &state, const DeviceColumn &sum_f64, const DeviceColumn &cnt_i64) {
    DeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64, LogicalType::DOUBLE);
    fused_stage_op::ExprProgBuilder pb(2u, TENZZA_DTYPE_F64);
    const double dz = 0.0, d1 = 1.0;
    int64_t zb = 0LL, ob = 0LL;
    std::memcpy(&zb, &dz, 8u); std::memcpy(&ob, &d1, 8u);
    pb.Emit(TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    pb.Emit(TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    pb.Emit(TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, zb);
    pb.Emit(TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_F64, 0u, 0u, ob);
    pb.Emit(TENZZA_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TENZZA_DTYPE_BOOL);
    pb.Emit(TENZZA_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TENZZA_DTYPE_F64);
    pb.Emit(TENZZA_EOP_DIVIDE, 6u, 0u, 5u, 0u, TENZZA_DTYPE_F64);
    std::vector<const DeviceColumn *> ins = {&sum_f64, &cnt_f64};
    return RunCompiledProgramOnGpu(state, pb.prog, ins, LogicalType::DOUBLE);
}

DeviceColumn ComputeAvgI128DivExact(ExecRuntimeState &state, const DeviceColumn &sum_col,
                                    const DeviceColumn &cnt_col, uint8_t avg_mode, uint8_t dec_scale) {
    if (sum_col.dtype != TENZZA_DTYPE_I128 || cnt_col.dtype != TENZZA_DTYPE_I64)
        return ComputeAvgDivOnGpu(state, CastColumnOnGpu(state, sum_col, LogicalType::DOUBLE), cnt_col);
    const uint64_t G = sum_col.row_count; const int32_t dev = state.device_id;
    if (G == 0ULL) return AllocateDeviceColumn(LogicalType::DOUBLE, TENZZA_DTYPE_F64, 0ULL, 0ULL, true, dev);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    DeviceColumn sf = sum_col.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(sum_col, dev) : ShareColumn(sum_col);
    DeviceColumn cf = cnt_col.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(cnt_col, dev) : ShareColumn(cnt_col);
    std::vector<TenzzaI128> hs(G); std::vector<int64_t> hc(G);
    CheckPrimStatus(papi.memcpy_d2h(hs.data(), sf.data.Data(), G * sizeof(TenzzaI128), dev), "morsel avg sum d2h");
    CheckPrimStatus(papi.memcpy_d2h(hc.data(), cf.data.Data(), G * sizeof(int64_t), dev), "morsel avg cnt d2h");
    const size_t nw = BitmaskWordCount(G); std::vector<uint64_t> hsv, hcv, hvo(nw, 0ULL);
    if (sf.has_nulls && sf.ValidBitsPtr()) { hsv.resize(nw, 0ULL); CheckPrimStatus(papi.memcpy_d2h(hsv.data(), sf.ValidBitsPtr(), nw * sizeof(uint64_t), dev), "morsel avg sv d2h"); }
    if (cf.has_nulls && cf.ValidBitsPtr()) { hcv.resize(nw, 0ULL); CheckPrimStatus(papi.memcpy_d2h(hcv.data(), cf.ValidBitsPtr(), nw * sizeof(uint64_t), dev), "morsel avg cv d2h"); }
    std::vector<double> ho(G, 0.0); bool any_null = false;
    const double dscale = (dec_scale > 0u && dec_scale <= 38u) ? Hugeint::Cast<double>(Hugeint::POWERS_OF_TEN[dec_scale]) : 1.0;
    for (uint64_t g = 0ULL; g < G; ++g) {
        if ((!hsv.empty() && ((hsv[g >> 6u] >> (g & 63u)) & 1ULL) == 0ULL) ||
            (!hcv.empty() && ((hcv[g >> 6u] >> (g & 63u)) & 1ULL) == 0ULL) || hc[g] <= 0LL) { any_null = true; continue; }
        hvo[g >> 6u] |= (1ULL << (g & 63u));
        ho[g] = (avg_mode == 2u)
            ? (static_cast<double>(static_cast<__int128>((static_cast<unsigned __int128>(static_cast<uint64_t>(hs[g].hi)) << 64u) | hs[g].lo)) /
               (static_cast<double>(static_cast<uint64_t>(hc[g])) * dscale))
            : subtree_multi_agg_detail::DivI128ByU64ScaleToDoubleExact(hs[g].lo, hs[g].hi, static_cast<uint64_t>(hc[g]), dec_scale);
    }
    DeviceColumn dst = AllocateDeviceColumn(LogicalType::DOUBLE, TENZZA_DTYPE_F64, G, 0ULL, any_null, dev);
    CheckPrimStatus(papi.memcpy_h2d(dst.data.Data(), ho.data(), G * sizeof(double), dev), "morsel avg out h2d");
    if (any_null) CheckPrimStatus(papi.memcpy_h2d(dst.valid_bits.Data(), hvo.data(), nw * sizeof(uint64_t), dev), "morsel avg valid h2d");
    dst.has_nulls = any_null; return dst;
}

} // namespace

uint64_t GetConfiguredMorselRows(ClientContext &context) {
    return scan_source_detail::ReadConfiguredMorselRows(context);
}

bool TryExecuteMorselScanFilterProjPipeline(ExecRuntimeState &state, const ExecNode &root_node, DeviceTable &out_table) {
    if (!state.use_morsel_pipeline) return false;
    std::vector<const ExecNode *> ops;
    const ExecNode *leaf = nullptr;
    if (!scan_source_detail::UnwindLinearScanFilterProjChain(root_node, ops, leaf) ||
        !leaf || leaf->kind != ExecNodeKind::SEQ_SCAN) return false;
    MorselMode mode = MorselMode::WholeResident; uint64_t mrows = 0ULL; uint32_t ns = 2u;
    if (!scan_source_detail::ResolveUnifiedMorselPlan(state, *leaf, mode, mrows, ns)) return false;
    PipelineStreamContext stream_ctx(static_cast<DeviceId>(state.device_id), ns, state.cancel_token_handle);
    return scan_source_detail::TryExecuteScanFilterProjStageOnPipeline(state, root_node, stream_ctx, out_table);
}

bool TryExecuteMorselAggregatePipeline(ExecRuntimeState &state, const ExecNode &agg_node,
                                       DeviceTable &out_table, const GroupedAggExecOptions *override_opts) {
    if (!state.use_morsel_pipeline || !state.forced_variant.empty() || agg_node.kind != ExecNodeKind::AGGREGATE ||
        agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    std::vector<MorselAggSpecInfo> infos;
    std::vector<const ExecNode *> ops;
    const ExecNode *leaf = nullptr;
    if (!AnalyzeMorselDecomposableAggs(agg_node, infos) ||
        !scan_source_detail::UnwindLinearScanFilterProjChain(*agg_node.children[0], ops, leaf) ||
        !leaf || leaf->kind != ExecNodeKind::SEQ_SCAN) return false;
    MorselMode mode = MorselMode::WholeResident; uint64_t mrows = 0ULL; uint32_t ns = 2u;
    if (!scan_source_detail::ResolveUnifiedMorselPlan(state, *leaf, mode, mrows, ns)) return false;
    if (scan_source_detail::ReadConfiguredMorselRows(state.exec_ctx.client) == 0ULL &&
        ShouldYieldMorselAggToDictLift(state, agg_node, ops, *leaf, override_opts)) return false;

    const size_t num_keys = agg_node.groups.size(), num_aggs = agg_node.expressions.size();
    ExecNode partial_node, merge_node;
    partial_node.kind = merge_node.kind = ExecNodeKind::AGGREGATE;
    partial_node.has_agg_filters = agg_node.has_agg_filters;
    for (size_t k = 0u; k < num_keys; ++k) {
        partial_node.groups.push_back(agg_node.groups[k]->Copy());
        partial_node.output_types.push_back(agg_node.output_types[k]);
        partial_node.output_bindings.push_back(ColumnBinding(0, k));
        merge_node.groups.push_back(make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k));
        merge_node.output_types.push_back(agg_node.output_types[k]);
        merge_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    size_t next_pcol = num_keys;
    std::vector<uint8_t> cast_i64;
    auto push_merge = [&](const BoundAggregateExpression &orig, const char *fn, const LogicalType &rt,
                          const LogicalType &it, size_t slot, uint8_t ci64) {
        auto mu = orig.Copy(); auto &m = mu->Cast<BoundAggregateExpression>();
        m.function.name = fn; m.return_type = rt; m.filter.reset(); m.children.clear();
        m.children.push_back(make_uniq<BoundReferenceExpression>(it, slot));
        merge_node.expressions.push_back(std::move(mu));
        merge_node.output_types.push_back(rt);
        merge_node.output_bindings.push_back(ColumnBinding(0, slot));
        cast_i64.push_back(ci64);
    };
    auto push_part = [&](unique_ptr<Expression> expr, const LogicalType &rt) -> size_t {
        const size_t slot = next_pcol++;
        partial_node.expressions.push_back(std::move(expr));
        partial_node.output_types.push_back(rt);
        partial_node.output_bindings.push_back(ColumnBinding(0, slot));
        return slot;
    };
    for (size_t a = 0u; a < num_aggs; ++a) {
        const auto &orig = agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        MorselAggSpecInfo &info = infos[a];
        if (info.kind == MORSEL_AGG_AVG) {
            auto psu = orig.Copy(); auto &ps = psu->Cast<BoundAggregateExpression>();
            const LogicalType sum_t = (info.avg_mode == 0u)
                ? LogicalType::DOUBLE
                : ((orig.children[0]->return_type.id() == LogicalTypeId::DECIMAL) ? LogicalType::DECIMAL(38, info.dec_scale) : LogicalType::HUGEINT);
            ps.function.name = "sum"; ps.return_type = sum_t;
            if (info.avg_mode == 0u && ps.children[0]->return_type.id() != LogicalTypeId::DOUBLE)
                ps.children[0] = BoundCastExpression::AddCastToType(state.exec_ctx.client, std::move(ps.children[0]), LogicalType::DOUBLE);
            info.col_a = push_part(std::move(psu), sum_t);
            auto pcu = orig.Copy(); auto &pc = pcu->Cast<BoundAggregateExpression>();
            pc.function.name = "count"; pc.return_type = LogicalType::BIGINT;
            info.col_b = push_part(std::move(pcu), LogicalType::BIGINT);
            push_merge(orig, "sum", sum_t, sum_t, info.col_a, 0u);
            push_merge(orig, "sum", LogicalType::HUGEINT, LogicalType::BIGINT, info.col_b, 1u);
        } else {
            info.col_a = push_part(orig.Copy(), orig.return_type);
            const bool is_cnt = (info.kind == MORSEL_AGG_COUNT);
            const char *mfn = (info.kind == MORSEL_AGG_MIN) ? "min" : (info.kind == MORSEL_AGG_MAX ? "max" : "sum");
            push_merge(orig, mfn, is_cnt ? LogicalType::HUGEINT : orig.return_type, orig.return_type, info.col_a, is_cnt ? 1u : 0u);
        }
    }
    auto merge_partials = [&](std::vector<DeviceTable> &parts) -> DeviceTable {
        DeviceTable cat = ConcatDeviceTablesOnGpu(state, parts, partial_node.output_types, partial_node.output_bindings);
        parts.clear();
        DeviceTable m = ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
        for (size_t i = 0u; i < cast_i64.size(); ++i) {
            if (cast_i64[i]) m.columns[num_keys + i] = CastColumnOnGpu(state, m.columns[num_keys + i], LogicalType::BIGINT);
        }
        m.bindings = partial_node.output_bindings;
        return m;
    };

    PipelineStreamContext stream_ctx(static_cast<DeviceId>(state.device_id), ns, state.cancel_token_handle);
    GpuScanSource source(state, *leaf, nullptr, &leaf->phys_plan, true);
    ScopedMorselAggRecursionGuard rec_guard(state);
    std::vector<DeviceTable> partials;
    uint64_t partial_rows = 0ULL;
    uint32_t midx = 0u;
    DeviceTable morsel;
    ScopedAggStreamSyncFirstGuard sync_guard(stream_ctx);
    bool is_single_res = false;
    while (source.NextDeviceTableMorsel(static_cast<DeviceId>(state.device_id),
                                        stream_ctx.GetStream(midx % stream_ctx.NumStreams()),
                                        midx % stream_ctx.NumStreams(), mrows, morsel, is_single_res)) {
        CheckQueryCancelled(state.exec_ctx.client);
        if (morsel.row_count > 0ULL && !ops.empty()) {
            morsel = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(state, ops, std::move(morsel));
        }
        if (morsel.row_count > 0ULL) {
            DeviceTable pt = ExecuteAggregateNodeOnTable(state, partial_node, std::move(morsel));
            if (pt.row_count > 0ULL) { partial_rows += pt.row_count; partials.push_back(std::move(pt)); }
        }
        morsel = DeviceTable();
        stream_ctx.SyncSlot(midx % stream_ctx.NumStreams());
        ++midx;
        if (partials.size() >= kRollingMergeBatchCount || (partials.size() >= 2u && partial_rows >= mrows)) {
            DeviceTable c = merge_partials(partials);
            partial_rows = c.row_count;
            partials.push_back(std::move(c));
        }
    }
    stream_ctx.SyncAll();

    if (partials.empty()) {
        if (num_keys > 0u || (override_opts && override_opts->has_limit &&
                              (override_opts->limit_k == 0ULL || override_opts->offset_m >= 1ULL))) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
            return true;
        }
        out_table = ExecuteAggregateNodeOnTable(
            state, agg_node,
            MakeEmptyTableFromSchema(agg_node.children[0]->output_types, agg_node.children[0]->output_bindings, state.device_id));
        return true;
    }

    DeviceTable merged = (partials.size() == 1u) ? std::move(partials[0]) : merge_partials(partials);
    DeviceTable final_tbl;
    final_tbl.row_count = merged.row_count; final_tbl.device_id = state.device_id;
    final_tbl.bindings = agg_node.output_bindings;
    for (size_t k = 0u; k < num_keys; ++k) final_tbl.columns.push_back(std::move(merged.columns[k]));
    for (size_t a = 0u; a < num_aggs; ++a) {
        final_tbl.columns.push_back(
            (infos[a].kind == MORSEL_AGG_AVG)
                ? ((infos[a].avg_mode != 0u)
                       ? ComputeAvgI128DivExact(state, merged.columns[infos[a].col_a], merged.columns[infos[a].col_b], infos[a].avg_mode, infos[a].dec_scale)
                       : ComputeAvgDivOnGpu(state, merged.columns[infos[a].col_a], merged.columns[infos[a].col_b]))
                : std::move(merged.columns[infos[a].col_a]));
    }
    if (override_opts && override_opts->has_limit) {
        const uint64_t off_m = override_opts->offset_m, lim_k = override_opts->limit_k;
        if (lim_k == 0ULL || off_m >= final_tbl.row_count) {
            out_table = MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings, state.device_id);
            return true;
        }
        if (override_opts->order_by_agg_idx < num_aggs) {
            const size_t ord_col = num_keys + override_opts->order_by_agg_idx;
            const bool has_sec = ((override_opts->sec_tiebreak_flags & 0x01u) != 0u) &&
                                 (override_opts->sec_tiebreak_key_idx < num_keys);
            DeviceTable sk_tbl; sk_tbl.row_count = final_tbl.row_count; sk_tbl.device_id = state.device_id;
            sk_tbl.columns.push_back(ShareColumn(final_tbl.columns[ord_col]));
            if (has_sec) sk_tbl.columns.push_back(ShareColumn(final_tbl.columns[override_opts->sec_tiebreak_key_idx]));
            std::vector<TenzzaColumnView> kviews;
            const TenzzaTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(sk_tbl, state.device_id, kviews);
            TenzzaSortKeySpec ks[2]; std::memset(ks, 0, sizeof(ks));
            ks[0].order_flags = (override_opts->order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) | TENZZA_ORDER_NULLS_LAST;
            if (has_sec) {
                ks[1].col_idx = 1u;
                ks[1].order_flags = (((override_opts->sec_tiebreak_flags & 0x02u) != 0u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                                    (((override_opts->sec_tiebreak_flags & 0x04u) != 0u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
            }
            TenzzaSortPlanDesc sp; std::memset(&sp, 0, sizeof(sp));
            sp.num_keys = has_sec ? 2u : 1u; sp.stable_tiebreak = 1u; sp.has_limit = 1u;
            sp.limit_k = lim_k; sp.offset_m = off_m; sp.keys = ks;
            DeviceBuffer d_ids(std::min<uint64_t>(lim_k, final_tbl.row_count - off_m) * sizeof(uint32_t), state.device_id);
            uint64_t out_cnt = 0ULL;
            DispatchSortMultiKey(kdesc, sp, d_ids.As<uint32_t>(), &out_cnt, state.device_id);
            state.RecordKernelLaunch(1ULL);
            final_tbl = GatherTable(final_tbl, d_ids.As<int32_t>(), out_cnt, false, state.device_id);
        } else {
            final_tbl = SliceTable(final_tbl, off_m, std::min<uint64_t>(lim_k, final_tbl.row_count - off_m), state.device_id);
        }
    }
    out_table = std::move(final_tbl);
    return true;
}

} // namespace tenzza
} // namespace duckdb
