// SPDX-License-Identifier: Apache-2.0
// Fused bounded Top-N directly over GpuColumnStore scan with RG ZoneMap pruning.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "executor/ops_internal.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/expr_eval.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {
using namespace ops_detail;
using namespace window_sort_setop_detail;
#ifdef TENZZA_PACKED_VARCHAR_130
namespace {

inline void AppendAllTzdbRowGroups(const TzdbTableHandle &tz, std::vector<RowGroupInfo> &rgs) {
    rgs.reserve(tz.rg_count());
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) if (const uint32_t rc = tz.row_count(rg)) { RowGroupInfo info; info.rg_idx = rg; info.row_start = tz.row_start(rg); info.row_count = rc; rgs.push_back(info); }
}
inline TenzzaColumnView MakeU32FlatView(const DeviceBuffer &buf, uint64_t rows) {
    TenzzaColumnView v{}; v.d_data = const_cast<void *>(buf.Data()); v.row_count = rows; v.dtype = TENZZA_DTYPE_U32; v.storage_kind = TENZZA_STORAGE_FLAT; return v;
}
inline void EvalOrderKeySpecs(ExecRuntimeState &state, const ExecNode &topn, const vector<unique_ptr<Expression>> &iords, const DeviceTable &in_tbl, DeviceTable &ktbl, std::vector<TenzzaSortKeySpec> &kspecs) {
    for (size_t i = 0u; i < topn.orders.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*iords[i]); TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
        ks.order_flags = gpu_micro::EncodeOrderFlags(topn.orders[i].type, topn.orders[i].null_order);
        ktbl.columns.push_back(EvaluateExprOnGpu(state, in_tbl, *iords[i], ExprLoweringSite::PROJECTION)); kspecs.push_back(ks);
    }
}
inline TenzzaSortPlanDesc MakeTopNPlan(const std::vector<TenzzaSortKeySpec> &ksp, uint64_t lim, uint64_t off) {
    TenzzaSortPlanDesc p{}; p.num_keys = static_cast<uint32_t>(ksp.size()); p.stable_tiebreak = 1u; p.has_limit = 1u; p.limit_k = lim; p.offset_m = off; p.keys = &ksp[0]; return p;
}

bool DispatchInlineExprStoreTopN(ExecRuntimeState &state, const ExecNode &topn, const vector<unique_ptr<Expression>> &iords,
                                 DeviceTable &oit, const uint64_t *d_fbits, uint64_t lim, uint64_t off, uint64_t eff_rows,
                                 DeviceBuffer &d_rids, uint64_t &ocnt) {
    const size_t nkeys = topn.orders.size();
    if (!GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() || (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu") ||
        !nkeys || nkeys != iords.size() || nkeys > TENZZA_SORT_MAX_KEYS || !oit.row_count || off >= eff_rows || !lim || oit.columns.size() > 255u) return false;
    std::vector<TenzzaSortKeySpec> ksp(nkeys); std::vector<LoweredExprProgram> progs(nkeys);
    std::vector<uint8_t> is_ek(nkeys, 0u), uex(oit.columns.size(), 0u); bool any_ek = false;
    for (size_t k = 0u; k < nkeys; ++k) {
        if (!iords[k] || ExprContainsErrorFunction(*iords[k])) return false;
        const Expression &oe = *iords[k]; CheckNonBinaryCollationOrThrow(oe);
        ksp[k] = TenzzaSortKeySpec{}; ksp[k].order_flags = gpu_micro::EncodeOrderFlags(topn.orders[k].type, topn.orders[k].null_order);
        idx_t ds = 0;
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && oe.Cast<BoundColumnRefExpression>().depth == 0 &&
            oit.FindColumnByBinding(oe.Cast<BoundColumnRefExpression>().binding, ds) && ds < oit.columns.size() && oit.columns[ds].logical_type == oe.return_type) {
            ksp[k].col_idx = static_cast<uint32_t>(ds); continue;
        }
        ExprLoweringOptions lo; lo.site = ExprLoweringSite::PROJECTION;
        LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(oe, lo);
        if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() || lp.program.collation_is_non_binary ||
            lp.program.output_dtype == TENZZA_DTYPE_I128 || lp.program.output_dtype == TENZZA_DTYPE_VARCHAR ||
            !lp.program.num_instructions || lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return false;
        std::vector<uint8_t> rm(lp.inputs.size(), 0u);
        for (size_t i = 0u; i < lp.inputs.size(); ++i) {
            idx_t sl = lp.inputs[i].is_bound_ref ? lp.inputs[i].ref_index : 0;
            if ((lp.inputs[i].is_bound_ref && sl >= oit.columns.size()) || (!lp.inputs[i].is_bound_ref && !oit.FindColumnByBinding(lp.inputs[i].binding, sl))) return false;
            const DeviceColumn &ic = oit.columns[sl];
            if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR || ic.IsNativeNested()) return false;
            rm[i] = static_cast<uint8_t>(sl); uex[sl] = 1u;
        }
        for (uint16_t pc = 0u; pc < lp.program.num_instructions; ++pc) {
            TenzzaExprInstr &ins = lp.program.instructions[pc];
            if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
            if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= rm.size()) return false; ins.src0_reg = rm[ins.src0_reg]; }
        }
        lp.program.num_inputs = static_cast<uint8_t>(oit.columns.size()); progs[k] = std::move(lp); is_ek[k] = 1u; any_ek = true;
    }
    if (oit.columns.empty() && !any_ek) return false;
    std::vector<TenzzaColumnView> ov; ov.reserve(oit.columns.size());
    for (size_t c = 0u; c < oit.columns.size(); ++c) {
        DeviceColumn &col = oit.columns[c]; if (col.IsNativeNested()) return false;
        if (uex[c]) { if (col.IsTransientDict() || col.IsIndexedStoreRef()) EnsureFlatOnGpu(col, state.device_id); }
        else if (col.IsTransientDict() && !col.dict_is_canonical) col = CanonicalizeTransientDictOnGpu(col, state.device_id);
        else if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) EnsureFlatOnGpu(col, state.device_id);
        ov.push_back(col.MakeViewAllowIndexed());
    }
    TenzzaTableDesc od{}; od.num_cols = static_cast<uint32_t>(ov.size()); od.row_count = oit.row_count; od.cols = ov.empty() ? nullptr : &ov[0];
    std::vector<const TenzzaExprProgramDesc *> pp(nkeys, nullptr);
    for (size_t k = 0u; k < nkeys; ++k) if (is_ek[k]) pp[k] = &progs[k].program;
    const uint64_t ocap = std::min<uint64_t>(lim, eff_rows - off);
    d_rids.Allocate(SaturatingMulU64(std::max<uint64_t>(1ULL, ocap), sizeof(uint32_t)), state.device_id); ocnt = 0ULL;
    const int32_t rc = TryDispatchSortMultiKeyExprFiltered(od, MakeTopNPlan(ksp, ocap, off), any_ek ? &pp[0] : nullptr,
                                                           d_fbits, d_rids.As<uint32_t>(), &ocnt, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL); return true;
}

// Exact order-key-first sampled-threshold pruning for bounded filtered Top-N over large
// store tables when primary order key k0 is fixed-width integral/temporal and filter touches VARCHAR.
bool OrderKeyThresholdFilteredTopN(ExecRuntimeState &state, const StoreScanSource &src,
                                   const ExecNode &snode, const ExecNode *mflt,
                                   const std::vector<StoreColSpec> &scan_out_specs,
                                   const StoreColSpec &o0s, bool o0_desc, bool o0_nf,
                                   uint64_t tw, std::unordered_map<uint32_t, DeviceColumn> &rrefs,
                                   DeviceBuffer &d_surv_out, uint64_t &surv_out, bool &has_sel_out) {
    const PhysicalType o0p = o0s.logical_type.InternalType();
    const bool is_signed = (o0p == PhysicalType::INT8 || o0p == PhysicalType::INT16 ||
                            o0p == PhysicalType::INT32 || o0p == PhysicalType::INT64);
    const bool is_unsigned = (o0p == PhysicalType::UINT8 || o0p == PhysicalType::UINT16 ||
                              o0p == PhysicalType::UINT32 || o0p == PhysicalType::UINT64);
    if (o0s.is_row_id || o0s.is_varchar || (!is_signed && !is_unsigned) ||
        src.total_rows < 1000000ULL || src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        tw == 0ULL || tw > 4096ULL) {
        return false;
    }
    std::vector<StoreColSpec> rfs; vector<ColumnBinding> rfb; vector<unique_ptr<Expression>> rfp; std::vector<uint8_t> rfu;
    if (!CollectStoreScanFilterSpecsAndPreds(src, snode, mflt, scan_out_specs, rfs, rfb, rfp, rfu) || rfp.empty()) return false;
    std::vector<StoreColSpec> afs; std::vector<size_t> asl; bool any_flt_vc = false;
    for (size_t fi = 0u; fi < rfs.size(); ++fi) {
        if (fi >= rfu.size() || rfu[fi]) { afs.push_back(rfs[fi]); asl.push_back(fi); any_flt_vc = any_flt_vc || rfs[fi].is_varchar; }
    }
    if (!any_flt_vc || afs.empty()) return false;
    for (size_t i = 0u; i < rfp.size(); ++i) {
        if (!rfp[i] || rfp[i]->IsVolatile() || rfp[i]->HasSubquery() || rfp[i]->CanThrow() || ExprContainsErrorFunction(*rfp[i])) return false;
        CheckNonBinaryCollationOrThrow(*rfp[i]);
    }
    std::vector<StoreColSpec> o0_one(1u, o0s);
    if (!EnsureStoreBaseColumnRefs(state, src, o0_one, rrefs)) return false;
    auto o0_rit = rrefs.find(o0s.cidx);
    if (o0_rit == rrefs.end()) return false;
    const DeviceColumn &o0_ref = o0_rit->second;
    bool o0_all_valid = !o0_ref.has_nulls;
    if (!o0_all_valid && src.tz && o0s.cidx < src.tz->num_cols()) {
        o0_all_valid = true;
        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
            const auto &cd = src.tz->chunk(o0s.cidx, rg);
            if (cd.row_count && cd.validity_mode != TZDB_VAL_ALL_VALID) { o0_all_valid = false; break; }
        }
    }

    static const uint64_t kSampleN = 2048ULL;
    std::vector<int32_t> h_sids(static_cast<size_t>(kSampleN), 0);
    for (uint64_t i = 0ULL; i < kSampleN; ++i) h_sids[static_cast<size_t>(i)] = static_cast<int32_t>(SaturatingMulU64(i, src.total_rows) / kSampleN);
    DeviceBuffer d_sids(kSampleN * sizeof(int32_t), state.device_id);
    CheckPrimStatus(GetPrimitivesApi().memcpy_h2d(d_sids.Data(), &h_sids[0], kSampleN * sizeof(int32_t), state.device_id), "TopNThresh:sids_h2d");
    DeviceColumn scol = GatherColumn(o0_ref, d_sids.As<int32_t>(), kSampleN, false, state.device_id);
    state.RecordKernelLaunch(1ULL);
    Vector svec(o0s.logical_type, static_cast<idx_t>(kSampleN));
    DownloadColumnToVector(scol, 0ULL, kSampleN, state.device_id, svec);

    struct SampleEnt { bool is_null; int64_t sv; uint64_t uv; uint32_t idx; };
    std::vector<SampleEnt> ents(static_cast<size_t>(kSampleN));
    const ValidityMask &vm = FlatVector::Validity(svec);
    for (uint32_t i = 0u; i < static_cast<uint32_t>(kSampleN); ++i) {
        SampleEnt &e = ents[i]; e.idx = i; e.is_null = !vm.RowIsValid(i); e.sv = 0LL; e.uv = 0ULL;
        if (e.is_null) continue;
        switch (o0p) {
        case PhysicalType::INT8: e.sv = FlatVector::GetData<int8_t>(svec)[i]; break;
        case PhysicalType::INT16: e.sv = FlatVector::GetData<int16_t>(svec)[i]; break;
        case PhysicalType::INT32: e.sv = FlatVector::GetData<int32_t>(svec)[i]; break;
        case PhysicalType::INT64: e.sv = FlatVector::GetData<int64_t>(svec)[i]; break;
        case PhysicalType::UINT8: e.uv = FlatVector::GetData<uint8_t>(svec)[i]; break;
        case PhysicalType::UINT16: e.uv = FlatVector::GetData<uint16_t>(svec)[i]; break;
        case PhysicalType::UINT32: e.uv = FlatVector::GetData<uint32_t>(svec)[i]; break;
        case PhysicalType::UINT64: e.uv = FlatVector::GetData<uint64_t>(svec)[i]; break;
        default: return false;
        }
    }
    std::sort(ents.begin(), ents.end(), [is_signed, o0_desc, o0_nf](const SampleEnt &a, const SampleEnt &b) {
        if (a.is_null != b.is_null) return o0_nf ? a.is_null : b.is_null;
        if (a.is_null) return a.idx < b.idx;
        if (is_signed) return o0_desc ? (a.sv > b.sv) : (a.sv < b.sv);
        return o0_desc ? (a.uv > b.uv) : (a.uv < b.uv);
    });

    const uint64_t target_rows = std::min<uint64_t>(500000ULL, std::max<uint64_t>(65536ULL, std::max<uint64_t>(SaturatingMulU64(tw, 64ULL), src.total_rows / 300ULL)));
    const size_t t_idx = std::min<size_t>(static_cast<size_t>(kSampleN) - 1u, std::max<size_t>(1u, static_cast<size_t>(SaturatingMulU64(target_rows, kSampleN) / src.total_rows)));
    const SampleEnt &tent = ents[t_idx];
    if (tent.is_null && !o0_nf) return false;

    const ColumnBinding k0_bind(0, 0);
    unique_ptr<Expression> k0_pred;
    if (tent.is_null) {
        auto isn = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
        isn->children.push_back(make_uniq<BoundColumnRefExpression>(o0s.logical_type, k0_bind));
        k0_pred = std::move(isn);
    } else {
        const Value tv = svec.GetValue(tent.idx);
        if (tv.IsNull()) return false;
        auto cmp = make_uniq<BoundComparisonExpression>(
            o0_desc ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_LESSTHANOREQUALTO,
            make_uniq<BoundColumnRefExpression>(o0s.logical_type, k0_bind),
            make_uniq<BoundConstantExpression>(tv));
        if (o0_nf && !o0_all_valid) {
            auto isn = make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NULL, LogicalType::BOOLEAN);
            isn->children.push_back(make_uniq<BoundColumnRefExpression>(o0s.logical_type, k0_bind));
            auto disj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR);
            disj->children.push_back(std::move(isn));
            disj->children.push_back(std::move(cmp));
            k0_pred = std::move(disj);
        } else k0_pred = std::move(cmp);
    }

    vector<ColumnBinding> o0_binds(1u, k0_bind);
    vector<unique_ptr<Expression>> k0_preds;
    k0_preds.push_back(std::move(k0_pred));
    DeviceBuffer d_zm_ids; uint64_t zm_cnt = 0ULL; bool has_zm_ids = false;
    if (src.tz) {
        RowGroupPruneResult zpr;
        if (PruneTzdbRowGroupsFromGpuPreds(*src.tz, o0_one, o0_binds, k0_preds, zpr)) {
            if (zpr.surviving.empty()) return false;
            if (zpr.pruned_rgs > 0u && SaturatingMulU64(zpr.surviving_rows, 2ULL) < src.total_rows &&
                pruner_helpers::BuildRowIdsFromRowGroupsOnGpu(state, zpr.surviving, d_zm_ids, zm_cnt) && zm_cnt > 0ULL) {
                has_zm_ids = true;
            }
        }
    }

    DeviceBuffer d_cand; uint64_t cand_cnt = 0ULL;
    if (has_zm_ids) {
        DeviceTable o0_sub; o0_sub.row_count = zm_cnt; o0_sub.device_id = state.device_id; o0_sub.bindings = o0_binds;
        o0_sub.columns.push_back(GatherColumn(o0_ref, d_zm_ids.As<int32_t>(), zm_cnt, false, state.device_id));
        state.RecordKernelLaunch(1ULL);
        DeviceBuffer d_loc, cbits; uint64_t pop = 0ULL; bool hpop = false;
        std::vector<const Expression *> raw_p(1u, k0_preds[0].get());
        if (pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(state, o0_sub, raw_p, ExprLoweringSite::WHERE_FILTER, cbits, nullptr, &pop, &hpop)) {
            if (hpop && (pop == 0ULL || pop > src.total_rows / 8ULL)) return false;
            d_loc.Allocate(SaturatingMulU64(hpop ? std::min<uint64_t>(pop, zm_cnt) : zm_cnt, sizeof(uint32_t)), state.device_id);
            CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, cbits.As<uint64_t>(), zm_cnt, d_loc.As<uint32_t>(), &cand_cnt, state.device_id), "TopNThresh:zm_select_bits");
            state.RecordKernelLaunch(1ULL);
        } else {
            DeviceColumn kp = EvaluateConjunctionOnGpu(state, o0_sub, k0_preds, ExprLoweringSite::WHERE_FILTER);
            if (kp.IsStoreRef()) EnsureFlatOnGpu(kp, state.device_id);
            cand_cnt = SelectNonZeroRowIds(state, kp, zm_cnt, d_loc, "TopNThresh:zm_select");
        }
        if (cand_cnt == 0ULL || cand_cnt > src.total_rows / 8ULL) return false;
        if (cand_cnt == zm_cnt) d_cand = std::move(d_zm_ids);
        else MapLocalRowIdsThroughSelection(state, d_zm_ids, zm_cnt, d_loc, cand_cnt, d_cand, "TopNThresh:zm_map");
    } else {
        DeviceTable o0_tbl; o0_tbl.row_count = src.total_rows; o0_tbl.device_id = state.device_id; o0_tbl.bindings = o0_binds;
        DeviceColumn c0 = ShareColumn(o0_ref); c0.logical_type = o0s.logical_type; o0_tbl.columns.push_back(std::move(c0));
        if (!EvalConjunctionToRowIdsOnGpu(state, o0_tbl, k0_preds, ExprLoweringSite::WHERE_FILTER, nullptr, 0ULL, d_cand, cand_cnt)) {
            DeviceBuffer cbits; uint64_t pop = 0ULL; bool hpop = false;
            std::vector<const Expression *> raw_p(1u, k0_preds[0].get());
            if (pruner_helpers::EvalFixedPredsDirectToBitmaskOnGpu(state, o0_tbl, raw_p, ExprLoweringSite::WHERE_FILTER, cbits, nullptr, &pop, &hpop)) {
                if (hpop && (pop == 0ULL || pop > src.total_rows / 8ULL)) return false;
                d_cand.Allocate(SaturatingMulU64(hpop ? std::min<uint64_t>(pop, src.total_rows) : src.total_rows, sizeof(uint32_t)), state.device_id);
                CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, cbits.As<uint64_t>(), src.total_rows, d_cand.As<uint32_t>(), &cand_cnt, state.device_id), "TopNThresh:select_bits");
                state.RecordKernelLaunch(1ULL);
            } else {
                DeviceColumn kp = EvaluateConjunctionOnGpu(state, o0_tbl, k0_preds, ExprLoweringSite::WHERE_FILTER);
                if (kp.IsStoreRef()) EnsureFlatOnGpu(kp, state.device_id);
                cand_cnt = SelectNonZeroRowIds(state, kp, src.total_rows, d_cand, "TopNThresh:select_bool");
            }
        }
        if (cand_cnt == 0ULL || cand_cnt > src.total_rows / 8ULL) return false;
    }

    try {
        std::vector<DeviceColumn> fc;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, afs, d_cand.As<int32_t>(), cand_cnt, rrefs, fc, &d_cand)) return false;
        DeviceTable ftbl; ftbl.row_count = cand_cnt; ftbl.device_id = state.device_id; ftbl.bindings = rfb; ftbl.columns.resize(rfs.size());
        for (size_t fi = 0u; fi < rfs.size(); ++fi) {
            ftbl.columns[fi].logical_type = rfs[fi].logical_type; ftbl.columns[fi].dtype = rfs[fi].dtype;
            ftbl.columns[fi].row_count = cand_cnt; ftbl.columns[fi].device_id = state.device_id;
        }
        for (size_t ai = 0u; ai < asl.size(); ++ai) ftbl.columns[asl[ai]] = std::move(fc[ai]);
        DeviceColumn fp = EvaluateConjunctionOnGpu(state, ftbl, rfp, ExprLoweringSite::WHERE_FILTER);
        if (fp.IsStoreRef()) EnsureFlatOnGpu(fp, state.device_id);
        DeviceBuffer sp; const uint64_t ss = SelectNonZeroRowIds(state, fp, cand_cnt, sp, "TopNThresh:filter_select");
        if (ss < tw) return false;
        if (ss == cand_cnt) d_surv_out = std::move(d_cand);
        else MapLocalRowIdsThroughSelection(state, d_cand, cand_cnt, sp, ss, d_surv_out, "TopNThresh:map_surv_ids");
        surv_out = ss; has_sel_out = (ss < src.total_rows);
        return true;
    } catch (const OutOfRangeException &) { return false; }
      catch (const ConversionException &) { return false; }
      catch (const InvalidInputException &) { return false; }
}
} // namespace

namespace ops_detail {
bool ExecuteTopNOverStoreScan(ExecRuntimeState &state, const ExecNode &topn,
                              DeviceTable &out_table, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : topn.phys_plan;
    if (IsWssTier1Base(state, &plan) || topn.kind != ExecNodeKind::TOP_N || !topn.has_limit || topn.limit_val < 0LL ||
        topn.orders.empty() || topn.orders.size() > TENZZA_SORT_MAX_KEYS || topn.children.size() != 1u || !topn.children[0] ||
        state.forced_variant == "sort.v2_multi_key_gpu") return false;
    ScopedWssActivePlanGuard pg(state, &plan);
    StoreScanProjFilterStack stack;
    if (!PeelStoreScanProjFilterStack(state, topn.children[0].get(), false, stack)) return false;
    const auto &mprojs = stack.mid_projs; const ExecNode *mflt = stack.mid_filter, *snode = stack.scan_node;
    const StoreScanSource &src = stack.src; const auto &bspecs = stack.base_specs; const auto &bbinds = stack.base_bindings; const auto &bbmap = stack.base_bind_to_slot;

    std::vector<std::vector<uint8_t>> mstrict(mprojs.size());
    for (size_t p = 0u; p < mprojs.size(); ++p) mstrict[p].assign(mprojs[p]->expressions.size(), 0u);
    if (!mprojs.empty()) {
        for (size_t k = 0u; k < topn.orders.size(); ++k) { if (!topn.orders[k].expression) return false; MarkUncondProjRefs(*topn.orders[k].expression, stack.mid_bmaps[0], mstrict[0]); }
        for (size_t p = 0u; p + 1u < mprojs.size(); ++p)
            for (size_t i = 0u; i < mprojs[p]->expressions.size(); ++i)
                if (mstrict[p][i] && mprojs[p]->expressions[i]) MarkUncondProjRefs(*mprojs[p]->expressions[i], stack.mid_bmaps[p + 1u], mstrict[p + 1u]);
    }
    std::vector<int> cslot(bspecs.size()); for (size_t i = 0u; i < bspecs.size(); ++i) cslot[i] = static_cast<int>(i);
    const vector<ColumnBinding> *cbinds = &bbinds; bool late_p = false, throw_o = false;
    for (size_t p = mprojs.size(); p > 0u; --p) {
        const size_t pi = p - 1u; const ExecNode *mp = mprojs[pi]; std::vector<int> nxt(mp->expressions.size(), -1);
        for (size_t i = 0u; i < mp->expressions.size(); ++i) {
            if (!mp->expressions[i]) return false;
            const Expression &pe = *mp->expressions[i]; CheckNonBinaryCollationOrThrow(pe); size_t sl = 0u;
            if (ast_analysis::ResolveExprColSlotAst(pe, *cbinds, cslot.size(), sl) && cslot[sl] >= 0 && bspecs[static_cast<size_t>(cslot[sl])].logical_type == pe.return_type) nxt[i] = cslot[sl];
            else { if (!ast_analysis::IsNonThrowingExpr(pe)) { if (!mstrict[pi][i] || pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe)) return false; throw_o = true; } late_p = true; }
        }
        cslot = std::move(nxt); cbinds = &mp->output_bindings; if (cslot.size() != cbinds->size()) return false;
    }

    vector<unique_ptr<Expression>> iords; std::unordered_set<uint64_t> obinds; std::unordered_set<idx_t> orefs;
    bool bad = false, ord_err = false, any_eo = false;
    for (size_t i = 0u; i < topn.orders.size(); ++i) {
        unique_ptr<Expression> oe;
        if (!topn.orders[i].expression || !InlineNormalizeStoreExpr(stack, *topn.orders[i].expression, 256u, oe) ||
            !ast_analysis::CollectExprRefsAst(*oe, obinds, orefs, bad) || bad || !orefs.empty()) return false;
        ord_err = ord_err || ExprContainsErrorFunction(*oe);
        if (oe->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) any_eo = true;
        else { auto bi = bbmap.find(PackBindingKey(oe->Cast<BoundColumnRefExpression>().binding)); if (bi == bbmap.end() || bspecs[bi->second].logical_type != oe->return_type) any_eo = true; }
        iords.push_back(std::move(oe));
    }
    std::vector<StoreColSpec> ospecs, fspecs; vector<ColumnBinding> obv; bool any_rid = false;
    for (auto it = obinds.begin(); it != obinds.end(); ++it) {
        auto bi = bbmap.find(*it); if (bi == bbmap.end()) return false;
        any_rid = any_rid || bspecs[bi->second].is_row_id; ospecs.push_back(bspecs[bi->second]); obv.push_back(bbinds[bi->second]);
    }
    if (!late_p) {
        const size_t nout = topn.projection_map.empty() ? cslot.size() : topn.projection_map.size();
        for (size_t i = 0u; i < nout; ++i) {
            const idx_t sc = topn.projection_map.empty() ? static_cast<idx_t>(i) : topn.projection_map[i];
            if (sc >= cslot.size() || cslot[sc] < 0) return false;
            fspecs.push_back(bspecs[static_cast<size_t>(cslot[sc])]);
        }
    } else for (size_t i = 0u; i < topn.projection_map.size(); ++i) if (topn.projection_map[i] >= cslot.size()) return false;

    const uint64_t off = (topn.has_offset && topn.offset_val > 0LL) ? static_cast<uint64_t>(topn.offset_val) : 0ULL, lim = static_cast<uint64_t>(topn.limit_val);
    auto ret_empty = [&]() -> bool {
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        out_table = MakeEmptyTableFromSchema(topn.output_types, topn.output_bindings, state.device_id); return true;
    };
    if (off >= src.total_rows || lim == 0ULL) return (throw_o && src.total_rows > 0ULL) ? false : ret_empty();

    const SortV2FilteredApi &fapi = GetSortV2FilteredApi();
    const bool has_flt = (snode->table_filters && !snode->table_filters->filters.empty()) || !snode->expressions.empty() || (mflt && !mflt->expressions.empty());
    std::unordered_map<uint32_t, DeviceColumn> rrefs;
    auto mat_win = [&](const int32_t *rp, const DeviceBuffer *rb, uint64_t cnt, const char *htag, DeviceTable &dst) -> bool {
        if (cnt == 0ULL) { dst = MakeEmptyTableFromSchema(topn.output_types, topn.output_bindings, state.device_id); return true; }
        if (!late_p) {
            if (MaterializeTinyTzdbRowsToHostTable(state, src, fspecs, topn.output_types, topn.output_bindings, rp, cnt, htag, dst)) return true;
            std::vector<DeviceColumn> fc; if (!MaterializeSelectedStoreColsOnGpu(state, src, fspecs, rp, cnt, rrefs, fc, rb)) return false;
            dst = DeviceTable(); dst.row_count = cnt; dst.device_id = state.device_id; dst.bindings = topn.output_bindings; dst.columns = std::move(fc); return true;
        }
        std::vector<DeviceColumn> bc; if (!MaterializeSelectedStoreColsOnGpu(state, src, bspecs, rp, cnt, rrefs, bc, rb)) return false;
        DeviceTable st; st.row_count = cnt; st.device_id = state.device_id; st.bindings = bbinds; st.columns = std::move(bc);
        for (size_t p = mprojs.size(); p > 0u; --p) {
            ScopedWssActivePlanGuard mpg(state, &mprojs[p - 1u]->phys_plan);
            st = ExecuteWssProjWithInput(state, *mprojs[p - 1u], std::move(st));
        }
        if (!topn.projection_map.empty()) {
            DeviceTable m; m.row_count = st.row_count; m.device_id = state.device_id; m.bindings = topn.output_bindings;
            for (size_t i = 0u; i < topn.projection_map.size(); ++i) m.columns.push_back(ShareColumn(st.columns[topn.projection_map[i]]));
            dst = std::move(m); return true;
        }
        st.bindings = topn.output_bindings; dst = std::move(st); return true;
    };

    // RG Zone-Map Top-K Pruning
    const uint64_t tw = (lim <= 65536ULL && off <= 65536ULL - lim) ? (off + lim) : 0ULL;
    if (tw >= 1ULL && tw <= 65536ULL && !ord_err && !throw_o && !any_rid &&
        (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") && iords[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &o0cr = iords[0]->Cast<BoundColumnRefExpression>();
        auto o0it = (o0cr.depth == 0) ? bbmap.find(PackBindingKey(o0cr.binding)) : bbmap.end();
        if (o0it != bbmap.end() && bspecs[o0it->second].logical_type == iords[0]->return_type) {
            const StoreColSpec &o0s = bspecs[o0it->second]; const PhysicalType o0p = o0s.logical_type.InternalType();
            const bool zok = !o0s.is_row_id && !o0s.is_varchar &&
                (o0p == PhysicalType::BOOL || o0p == PhysicalType::INT8 || o0p == PhysicalType::INT16 || o0p == PhysicalType::INT32 ||
                 o0p == PhysicalType::INT64 || o0p == PhysicalType::UINT8 || o0p == PhysicalType::UINT16 || o0p == PhysicalType::UINT32 || o0p == PhysicalType::UINT64);
            if (zok && ((src.tz && src.tz->rg_count() >= 2u) || (!has_flt && src.dt))) {
                const bool o0d = (topn.orders[0].type == OrderType::DESCENDING), o0nf = (topn.orders[0].null_order == OrderByNullType::NULLS_FIRST);
                std::vector<RowGroupInfo> rgs; size_t pp = 0u; bool ready = false, nflt = false;
                std::vector<StoreColSpec> rfs; vector<ColumnBinding> rfb; vector<unique_ptr<Expression>> rfp; std::vector<uint8_t> rfu;
                if (!has_flt) {
                    if (src.tz) { AppendAllTzdbRowGroups(*src.tz, rgs); ready = (rgs.size() >= 2u) && RowGroupPruner::OrderRowGroupsForTopKTzdb(*src.tz, o0s.cidx, o0s.logical_type, o0d, o0nf, rgs); }
                    else if (src.dt) {
                        RowGroupCollectionView rv; std::vector<StorageIndex> ec; vector<StorageIndex> es; vector<LogicalType> et; RowGroupPruneResult apr;
                        if (rv.Init(state.exec_ctx.client, *src.dt, ec) && RowGroupPruner::PruneRowGroupsFromTableFiltersView(rv, nullptr, es, et, apr) &&
                            apr.surviving.size() >= 2u && RowGroupPruner::OrderRowGroupsForTopKView(rv, o0s.cidx, o0s.logical_type, o0d, o0nf, apr.surviving)) { rgs = std::move(apr.surviving); ready = true; }
                    }
                    if (ready) pp = ast_analysis::PruneUnfilteredTopKRowGroupsByZoneMap(src.tz.get(), o0s.cidx, tw, o0d, o0nf, rgs);
                } else if (src.tz && CollectStoreScanFilterSpecsAndPreds(src, *snode, mflt, stack.scan_out_specs, rfs, rfb, rfp, rfu)) {
                    for (size_t i = 0u; i < rfp.size(); ++i) if (rfp[i]) CheckNonBinaryCollationOrThrow(*rfp[i]);
                    if (rfp.empty()) {
                        AppendAllTzdbRowGroups(*src.tz, rgs);
                        if (rgs.size() >= 2u && RowGroupPruner::OrderRowGroupsForTopKTzdb(*src.tz, o0s.cidx, o0s.logical_type, o0d, o0nf, rgs)) { pp = ast_analysis::PruneUnfilteredTopKRowGroupsByZoneMap(src.tz.get(), o0s.cidx, tw, o0d, o0nf, rgs); ready = true; }
                    } else {
                        RowGroupPruneResult zpr;
                        if (PruneTzdbRowGroupsFromGpuPreds(*src.tz, rfs, rfb, rfp, zpr)) {
                            if (zpr.surviving.empty()) { if (zpr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(zpr.pruned_rgs)); SetTzdbStorageStatsMeta(*src.tz); return ret_empty(); }
                            rgs = std::move(zpr.surviving); pp = zpr.pruned_rgs;
                        } else AppendAllTzdbRowGroups(*src.tz, rgs);
                        ready = (rgs.size() >= 2u) && RowGroupPruner::OrderRowGroupsForTopKTzdb(*src.tz, o0s.cidx, o0s.logical_type, o0d, o0nf, rgs); nflt = true;
                    }
                }
                bool zsep = false, owarm = !ospecs.empty();
                if (ready && rgs.size() >= 2u && rgs[0].has_order_minmax && rgs.back().has_order_minmax) {
                    const size_t ei = std::min<size_t>(rgs.size() / 8u, 7u), ti = (rgs.size() * 3u) / 4u;
                    if (rgs[ei].has_order_minmax && rgs[ti].has_order_minmax) zsep = o0d ? (rgs[ti].order_max < rgs[ei].order_min) : (rgs[ti].order_min > rgs[ei].order_max);
                }
                for (size_t oi = 0u; owarm && oi < ospecs.size(); ++oi) { TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT; if (!src.store || !MapStoreLayoutToStorageKind(src.store->has_col({src.table_hash, src.total_rows, ospecs[oi].cidx, 0u}), ospecs[oi].is_varchar, sk)) owarm = false; }
                if (ready && !rgs.empty() && !(owarm && (pp * 2u < rgs.size() + pp)) && (zsep || pp > rgs.size() / 4u)) {
                    size_t ld = 0u, up = rgs.size(), bsz = 1u, bidx = 0u; const size_t irgs = rgs.size(), bail = nflt ? 16u : 32u;
                    DeviceBuffer carry; uint64_t ccnt = 0ULL; bool rg_ok = true;
                    while (ld < up) {
                        if (pp == 0u && ld >= bail && (up - ld) > bail) { rg_ok = false; break; }
                        const size_t nxt = std::min<size_t>(up, ld + bsz); std::vector<RowGroupInfo> brgs(rgs.begin() + ld, rgs.begin() + nxt);
                        DeviceBuffer brids; uint64_t bcnt = 0ULL;
                        if (!pruner_helpers::BuildRowIdsFromRowGroupsOnGpu(state, brgs, brids, bcnt)) { rg_ok = false; break; }
                        try {
                            if (nflt && bcnt > 0ULL) {
                                std::vector<StoreColSpec> afs; std::vector<size_t> asl;
                                for (size_t fi = 0u; fi < rfs.size(); ++fi) if (fi >= rfu.size() || rfu[fi]) { afs.push_back(rfs[fi]); asl.push_back(fi); }
                                std::vector<DeviceColumn> fc; if (!MaterializeSelectedStoreColsOnGpu(state, src, afs, brids.As<int32_t>(), bcnt, rrefs, fc, &brids)) { rg_ok = false; break; }
                                DeviceTable ftbl; ftbl.row_count = bcnt; ftbl.device_id = state.device_id; ftbl.bindings = rfb; ftbl.columns.resize(rfs.size());
                                for (size_t fi = 0u; fi < rfs.size(); ++fi) { ftbl.columns[fi].logical_type = rfs[fi].logical_type; ftbl.columns[fi].dtype = rfs[fi].dtype; ftbl.columns[fi].row_count = bcnt; ftbl.columns[fi].device_id = state.device_id; }
                                for (size_t ai = 0u; ai < asl.size(); ++ai) ftbl.columns[asl[ai]] = std::move(fc[ai]);
                                DeviceColumn fp;
                                { ScopedWssActivePlanGuard fg(state, mflt ? &mflt->phys_plan : &snode->phys_plan); fp = EvaluateConjunctionOnGpu(state, ftbl, rfp, ExprLoweringSite::WHERE_FILTER); }
                                DeviceBuffer sp; const uint64_t ss = SelectNonZeroRowIds(state, fp, bcnt, sp, "TopNZoneMap:batch_filter_select");
                                if (ss == 0ULL) { bcnt = 0ULL; brids.Reset(); }
                                else if (ss < bcnt) { DeviceBuffer mp; MapLocalRowIdsThroughSelection(state, brids, bcnt, sp, ss, mp, "TopNZoneMap:batch_filter_map"); brids = std::move(mp); bcnt = ss; }
                            }
                            bool hk = false, kn = false; int64_t kv = 0LL;
                            if (bcnt > 0ULL) {
                                DeviceBuffer cr; const uint64_t cc = SaturatingAddU64(ccnt, bcnt);
                                if (ccnt == 0ULL) cr = std::move(brids);
                                else { cr.Allocate(SaturatingMulU64(cc, sizeof(uint32_t)), state.device_id); const TenzzaColumnView lv = MakeU32FlatView(carry, ccnt), rv = MakeU32FlatView(brids, bcnt); TenzzaColumnView dv = MakeU32FlatView(cr, cc); CheckPrimStatus(GetPrimitivesApi().elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL, &dv, state.device_id), "TopNZoneMap:cat_carry_batch_rids"); state.RecordKernelLaunch(1ULL); }
                                std::vector<DeviceColumn> oc; if (!MaterializeSelectedStoreColsOnGpu(state, src, ospecs, cr.As<int32_t>(), cc, rrefs, oc, &cr)) { rg_ok = false; break; }
                                DeviceTable oin, ktbl; oin.row_count = ktbl.row_count = cc; oin.device_id = ktbl.device_id = state.device_id; oin.bindings = obv; oin.columns = std::move(oc);
                                std::vector<TenzzaSortKeySpec> ksp; EvalOrderKeySpecs(state, topn, iords, oin, ktbl, ksp);
                                std::vector<TenzzaColumnView> kvs; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kvs);
                                const uint64_t want = std::min<uint64_t>(tw, cc); DeviceBuffer dpos(SaturatingMulU64(want, sizeof(uint32_t)), state.device_id); uint64_t ocnt = 0ULL;
                                DispatchSortMultiKey(kd, MakeTopNPlan(ksp, want, 0ULL), dpos.As<uint32_t>(), &ocnt, state.device_id); state.RecordKernelLaunch(1ULL);
                                if (ocnt == 0ULL) { carry.Reset(); ccnt = 0ULL; }
                                else {
                                    DeviceBuffer nc; MapLocalRowIdsThroughSelection(state, cr, cc, dpos, ocnt, nc, "TopNZoneMap:map_win_rids"); carry = std::move(nc); ccnt = ocnt;
                                    if (ocnt >= tw) { DeviceColumn kc = GatherColumn(ktbl.columns[0], dpos.As<int32_t>() + (tw - 1ULL), 1ULL, false, state.device_id); Vector ov(kc.logical_type, 1); DownloadColumnToVector(kc, 0ULL, 1ULL, state.device_id, ov); hk = ast_analysis::ExtractTopKKeyInt64(ov.GetValue(0), kc.logical_type, kn, kv); }
                                }
                            }
                            ld = nxt; bsz = std::min<size_t>(bsz * 2u, 16u);
                            if (hk) while (up > ld && RowGroupPruner::CanTerminateTopKBeforeRowGroup(ccnt, tw, kn, kv, rgs[up - 1u], o0d, o0nf)) --up;
                            if (++bidx >= 3u && ld < up && (irgs - up) * 4u < (irgs - ld) && (up - ld) > 4u) { rg_ok = false; break; }
                        } catch (const OutOfRangeException &) { rg_ok = false; break; } catch (const ConversionException &) { rg_ok = false; break; } catch (const InvalidInputException &) { rg_ok = false; break; }
                    }
                    if (rg_ok) {
                        const size_t tp = pp + (rgs.size() - ld); if (tp > 0u) AddStorageRgPruned(static_cast<int64_t>(tp));
                        if (src.tz) SetTzdbStorageStatsMeta(*src.tz);
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                        if (ccnt <= off) { out_table = MakeEmptyTableFromSchema(topn.output_types, topn.output_bindings, state.device_id); return true; }
                        const uint64_t fc = std::min<uint64_t>(lim, ccnt - off); DeviceBuffer ds; const DeviceBuffer *fb = &carry;
                        if (off > 0ULL) { DeviceBuffer seq = MakeArangeI32OnGpu(static_cast<int64_t>(off), fc, state.device_id); MapLocalRowIdsThroughSelection(state, carry, ccnt, seq, fc, ds, "TopNZoneMap:slice_offset_rids"); state.RecordKernelLaunch(1ULL); fb = &ds; }
                        return mat_win(fb->As<int32_t>(), fb, fc, "ExecuteTopNOverStoreScan:rg_topk_d2h", out_table);
                    }
                }
            }
        }
    }

    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    bool ord_vc = false, cold_ov = (live_hr == 0ULL), all_res = !ospecs.empty();
    const uint64_t bb = (has_flt && src.tz) ? EstimateCoordinatedStoreBudgetBytes() : 0ULL;
    uint64_t nb = (has_flt && src.tz) ? GetStoreResidentBytesSafe(src) : 0ULL;
    for (size_t i = 0u; i < ospecs.size(); ++i) {
        ord_vc = ord_vc || ospecs[i].is_varchar; if (ospecs[i].is_row_id) { all_res = false; continue; }
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (!src.store || !MapStoreLayoutToStorageKind(src.store->has_col({src.table_hash, src.total_rows, ospecs[i].cidx, 0u}), ospecs[i].is_varchar, sk)) {
            all_res = false;
            if (has_flt && src.tz && bb > 0ULL) {
                nb = SaturatingAddU64(nb, EstimateTzdbFullColGpuBytes(*src.tz, ospecs[i]));
                if (nb > bb) cold_ov = true;
            }
        }
    }
    const bool fet = (plan.fusion_boundary == GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN ||
                      topn.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN);
    const bool esa = GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered();
    bool has_sel = false, thresh_ok = false; DeviceBuffer d_surv, dbm; uint64_t surv = src.total_rows; DeviceColumn pcol;
    if (has_flt && tw >= 1ULL && tw <= 4096ULL && !ord_err && !throw_o && !any_rid &&
        (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") &&
        iords[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &o0cr = iords[0]->Cast<BoundColumnRefExpression>();
        auto o0it = (o0cr.depth == 0) ? bbmap.find(PackBindingKey(o0cr.binding)) : bbmap.end();
        if (o0it != bbmap.end() && bspecs[o0it->second].logical_type == iords[0]->return_type) {
            const bool o0d = (topn.orders[0].type == OrderType::DESCENDING);
            const bool o0nf = (topn.orders[0].null_order == OrderByNullType::NULLS_FIRST);
            {
                ScopedWssActivePlanGuard fg(state, mflt ? &mflt->phys_plan : &snode->phys_plan);
                thresh_ok = OrderKeyThresholdFilteredTopN(state, src, *snode, mflt, stack.scan_out_specs,
                                                          bspecs[o0it->second], o0d, o0nf, tw, rrefs,
                                                          d_surv, surv, has_sel);
            }
        }
    }
    const bool try_fd = !thresh_ok && has_flt && (fapi.Available() || esa) && !ord_err && !any_rid && !cold_ov &&
                        (ord_vc || ospecs.size() > 2u || src.total_rows > 250000000ULL || (all_res && src.total_rows >= 131072ULL && off <= 65536ULL && lim <= 65536ULL - off) || ((any_eo || fet) && esa));
    if (!thresh_ok) {
        ScopedWssActivePlanGuard fg(state, mflt ? &mflt->phys_plan : &snode->phys_plan);
        if (!EvalStoreScanFiltersToSelection(state, src, *snode, mflt, stack.scan_out_specs, rrefs, has_sel, d_surv, surv, &pcol, try_fd, ord_vc, false, &dbm, &snode->phys_plan)) return false;
    }

    if (try_fd && has_sel && (!dbm.Empty() || (pcol.row_count == src.total_rows && pcol.dtype == TENZZA_DTYPE_BOOL))) {
        const bool hbm = !dbm.Empty(); DeviceBuffer fb = hbm ? std::move(dbm) : PackBoolColumnToBitmaskOnGpu(pcol, state.device_id); if (!hbm) state.RecordKernelLaunch(1ULL);
        uint64_t ps = 0ULL; const bool hpop = !fb.Empty() && TryCountBitmaskSetBitsOnGpu(state, fb, src.total_rows, ps);
        if (hpop && (ps == 0ULL || off >= ps || lim == 0ULL)) return (ps > 0ULL && throw_o) ? false : ret_empty();
        std::vector<DeviceColumn> oic;
        if (!(hpop && !ord_vc && !any_eo && !fet && ps <= 4194304ULL && SaturatingMulU64(ps, 16ULL) < src.total_rows) && MaterializeSelectedStoreColsOnGpu(state, src, ospecs, nullptr, src.total_rows, rrefs, oic)) {
            DeviceTable oit; oit.row_count = src.total_rows; oit.device_id = state.device_id; oit.bindings = obv; oit.columns = std::move(oic);
            if ((any_eo || fet) && esa && !fb.Empty()) { DeviceBuffer er; uint64_t ec = 0ULL; if (DispatchInlineExprStoreTopN(state, topn, iords, oit, fb.As<uint64_t>(), lim, off, hpop ? ps : src.total_rows, er, ec)) return mat_win(er.As<int32_t>(), &er, ec, "ExecuteTopNOverStoreScan:expr_filtered_rids_d2h", out_table); }
            if (fapi.Available()) {
                DeviceTable ktbl; ktbl.row_count = src.total_rows; ktbl.device_id = state.device_id; std::vector<TenzzaSortKeySpec> ksp; bool kok = true;
                try { EvalOrderKeySpecs(state, topn, iords, oit, ktbl, ksp); } catch (const OutOfRangeException &) { kok = false; } catch (const ConversionException &) { kok = false; } catch (const InvalidInputException &) { kok = false; }
                if (kok) {
                    std::vector<TenzzaColumnView> kvs; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kvs);
                    const uint64_t ocap = std::min<uint64_t>(lim, src.total_rows - off); DeviceBuffer dr(SaturatingMulU64(ocap, sizeof(uint32_t)), state.device_id); uint64_t oc = 0ULL; const TenzzaSortPlanDesc pl = MakeTopNPlan(ksp, ocap, off);
                    if (fapi.multi_key_filtered(&kd, &pl, fb.As<uint64_t>(), dr.As<uint32_t>(), &oc, state.device_id) == TENZZA_SORT_OK) { state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL); return mat_win(dr.As<int32_t>(), &dr, oc, "ExecuteTopNOverStoreScan:host_direct_rids_d2h", out_table); }
                }
            }
        }
        if (!fb.Empty()) { d_surv.Allocate(SaturatingMulU64(hpop ? std::min<uint64_t>(ps, src.total_rows) : src.total_rows, sizeof(uint32_t)), state.device_id); CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, fb.As<uint64_t>(), src.total_rows, d_surv.As<uint32_t>(), &surv, state.device_id), "ExecuteTopNOverStoreScan:fallback_select_nonzero_bits"); state.RecordKernelLaunch(1ULL); }
        else surv = SelectNonZeroRowIds(state, pcol, src.total_rows, d_surv, "ExecuteTopNOverStoreScan:fallback_select_nonzero");
        has_sel = (surv < src.total_rows);
    }
    if (!surv || off >= surv || !lim) return (surv > 0ULL && throw_o) ? false : ret_empty();
    const bool zcm = has_sel && ord_vc && surv > 10000000ULL && !any_eo && pcol.row_count == src.total_rows && pcol.dtype == TENZZA_DTYPE_BOOL && topn.orders.size() < TENZZA_SORT_MAX_KEYS, urids = has_sel && !zcm;
    std::vector<DeviceColumn> oic; if (!MaterializeSelectedStoreColsOnGpu(state, src, ospecs, urids ? d_surv.As<int32_t>() : nullptr, urids ? surv : src.total_rows, rrefs, oic, urids ? &d_surv : nullptr)) return false;
    DeviceTable oit; oit.row_count = urids ? surv : src.total_rows; oit.device_id = state.device_id; oit.bindings = obv; oit.columns = std::move(oic);
    if ((any_eo || fet) && !zcm && !ord_err && esa) {
        DeviceBuffer ep, dm; uint64_t ec = 0ULL;
        if (DispatchInlineExprStoreTopN(state, topn, iords, oit, nullptr, lim, off, oit.row_count, ep, ec)) {
            if (!ec) return mat_win(nullptr, nullptr, 0ULL, "", out_table);
            const int32_t *rp = ep.As<int32_t>(); const DeviceBuffer *rb = &ep;
            if (has_sel) { MapLocalRowIdsThroughSelection(state, d_surv, surv, ep, ec, dm, "ExecuteTopNOverStoreScan:map_expr_rids"); rp = dm.As<int32_t>(); rb = &dm; }
            return mat_win(rp, rb, ec, "ExecuteTopNOverStoreScan:expr_rids_d2h", out_table);
        }
    }
    DeviceTable ktbl; ktbl.row_count = oit.row_count; ktbl.device_id = state.device_id; std::vector<TenzzaSortKeySpec> ksp;
    if (zcm) { gpu_micro::GpuProg fp; const uint8_t rb = fp.In(pcol); ktbl.columns.push_back(fp.Run(state, fp.Sel(rb, fp.Const(TENZZA_DTYPE_U8, 1LL), fp.Const(TENZZA_DTYPE_U8, 0LL), TENZZA_DTYPE_U8), TENZZA_DTYPE_U8, LogicalType::UTINYINT)); TenzzaSortKeySpec ks0{}; ks0.order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST; ksp.push_back(ks0); }
    EvalOrderKeySpecs(state, topn, iords, oit, ktbl, ksp);
    std::vector<TenzzaColumnView> kvs; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kvs);
    const uint64_t clim = std::min<uint64_t>(lim, surv - off); DeviceBuffer dpos(SaturatingMulU64(clim, sizeof(uint32_t)), state.device_id), dfinal; uint64_t ocnt = 0ULL;
    DispatchSortMultiKey(kd, MakeTopNPlan(ksp, clim, off), dpos.As<uint32_t>(), &ocnt, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL);
    const int32_t *rp = dpos.As<int32_t>(); const DeviceBuffer *rb = &dpos;
    if (urids && ocnt > 0ULL) { MapLocalRowIdsThroughSelection(state, d_surv, surv, dpos, ocnt, dfinal, "ExecuteTopNOverStoreScan:map_rids"); rp = dfinal.As<int32_t>(); rb = &dfinal; }
    return mat_win(rp, rb, ocnt, "ExecuteTopNOverStoreScan:host_direct_rids2_d2h", out_table);
}
bool TryExecuteTopNOverStoreScan(ExecRuntimeState &s, const ExecNode &t, DeviceTable &o) { return ExecuteTopNOverStoreScan(s, t, o, nullptr); } // ZT-TEMP-ALIAS
} // namespace ops_detail
#endif
} // namespace tenzza
} // namespace duckdb
