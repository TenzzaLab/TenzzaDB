// SPDX-License-Identifier: Apache-2.0
// Fused bounded Top-N directly over GpuColumnStore scan with RG ZoneMap pruning.
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/ops_internal.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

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
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const uint32_t rc = tz.row_count(rg);
        if (rc == 0u) continue;
        RowGroupInfo info; info.rg_idx = rg; info.row_start = tz.row_start(rg); info.row_count = rc;
        rgs.push_back(info);
    }
}

inline TenzzaColumnView MakeU32FlatView(const DeviceBuffer &buf, uint64_t rows) {
    TenzzaColumnView v{}; v.d_data = const_cast<void *>(buf.Data()); v.row_count = rows;
    v.dtype = TENZZA_DTYPE_U32; v.storage_kind = TENZZA_STORAGE_FLAT;
    return v;
}

inline void EvalOrderKeySpecs(ExecRuntimeState &state, const ExecNode &topn_node,
                              const vector<unique_ptr<Expression>> &inlined_orders,
                              const DeviceTable &in_tbl, DeviceTable &ktbl,
                              std::vector<TenzzaSortKeySpec> &kspecs) {
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*inlined_orders[i]);
        TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
        ks.order_flags = EncodeSortOrderFlags(topn_node.orders[i].type, topn_node.orders[i].null_order);
        ktbl.columns.push_back(EvaluateExprOnGpu(state, in_tbl, *inlined_orders[i], ExprLoweringSite::PROJECTION));
        kspecs.push_back(ks);
    }
}

bool TryDispatchInlineExprStoreTopN(ExecRuntimeState &state, const ExecNode &topn_node,
                                    const vector<unique_ptr<Expression>> &inlined_orders,
                                    DeviceTable &ord_in_table, const uint64_t *d_filter_bits_or_null,
                                    uint64_t limit_k, uint64_t offset_m, uint64_t eff_rows,
                                    DeviceBuffer &d_out_rids_out, uint64_t &out_count_out) {
    if (!GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered()) return false;
    if (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu") return false;
    const size_t nkeys = topn_node.orders.size();
    if (!nkeys || nkeys != inlined_orders.size() || nkeys > TENZZA_SORT_MAX_KEYS ||
        ord_in_table.row_count == 0ULL || offset_m >= eff_rows || limit_k == 0ULL || ord_in_table.columns.size() > 255u) return false;

    std::vector<TenzzaSortKeySpec> kspecs(nkeys); std::vector<LoweredExprProgram> progs(nkeys);
    std::vector<uint8_t> is_ek(nkeys, 0u), used_expr(ord_in_table.columns.size(), 0u); bool any_ek = false;
    for (size_t k = 0u; k < nkeys; ++k) {
        if (!inlined_orders[k] || ExprContainsErrorFunction(*inlined_orders[k])) return false;
        const Expression &oe = *inlined_orders[k]; CheckNonBinaryCollationOrThrow(oe);
        std::memset(&kspecs[k], 0, sizeof(TenzzaSortKeySpec));
        kspecs[k].order_flags = EncodeSortOrderFlags(topn_node.orders[k].type, topn_node.orders[k].null_order);
        idx_t dslot = 0;
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
            oe.Cast<BoundColumnRefExpression>().depth == 0 &&
            ord_in_table.FindColumnByBinding(oe.Cast<BoundColumnRefExpression>().binding, dslot) &&
            dslot < ord_in_table.columns.size() && ord_in_table.columns[dslot].logical_type == oe.return_type) {
            kspecs[k].col_idx = static_cast<uint32_t>(dslot); continue;
        }
        ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::PROJECTION;
        LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(oe, lopts);
        if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() || lp.program.collation_is_non_binary != 0u ||
            lp.program.output_dtype == TENZZA_DTYPE_I128 || lp.program.output_dtype == TENZZA_DTYPE_VARCHAR ||
            lp.program.num_instructions == 0u || lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) return false;
        std::vector<uint8_t> remap(lp.inputs.size(), 0u);
        for (size_t i = 0u; i < lp.inputs.size(); ++i) {
            idx_t slot = 0;
            if (lp.inputs[i].is_bound_ref) { if (lp.inputs[i].ref_index >= ord_in_table.columns.size()) return false; slot = lp.inputs[i].ref_index; }
            else if (!ord_in_table.FindColumnByBinding(lp.inputs[i].binding, slot)) return false;
            const DeviceColumn &ic = ord_in_table.columns[slot];
            if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR || ic.IsNativeNested()) return false;
            remap[i] = static_cast<uint8_t>(slot); used_expr[slot] = 1u;
        }
        for (uint16_t pc = 0u; pc < lp.program.num_instructions; ++pc) {
            TenzzaExprInstr &ins = lp.program.instructions[pc];
            if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
            if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= remap.size()) return false; ins.src0_reg = remap[ins.src0_reg]; }
        }
        lp.program.num_inputs = static_cast<uint8_t>(ord_in_table.columns.size());
        progs[k] = std::move(lp); is_ek[k] = 1u; any_ek = true;
    }
    if (ord_in_table.columns.empty() && !any_ek) return false;
    for (size_t c = 0u; c < ord_in_table.columns.size(); ++c) {
        DeviceColumn &col = ord_in_table.columns[c]; if (col.IsNativeNested()) return false;
        if (used_expr[c]) { if (col.IsTransientDict() || col.IsIndexedStoreRef()) EnsureFlatOnGpu(col, state.device_id); }
        else if (col.IsTransientDict() && !col.dict_is_canonical) col = CanonicalizeTransientDictOnGpu(col, state.device_id);
        else if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) EnsureFlatOnGpu(col, state.device_id);
    }
    std::vector<TenzzaColumnView> ov; ov.reserve(ord_in_table.columns.size());
    for (size_t c = 0u; c < ord_in_table.columns.size(); ++c) ov.push_back(ord_in_table.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc od{}; od.num_cols = static_cast<uint32_t>(ov.size()); od.row_count = ord_in_table.row_count; od.cols = ov.empty() ? nullptr : &ov[0];
    std::vector<const TenzzaExprProgramDesc *> pptrs(nkeys, nullptr);
    for (size_t k = 0u; k < nkeys; ++k) if (is_ek[k]) pptrs[k] = &progs[k].program;
    const uint64_t ocap = std::min<uint64_t>(limit_k, eff_rows - offset_m);
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(nkeys); plan.stable_tiebreak = 1u;
    plan.has_limit = 1u; plan.limit_k = ocap; plan.offset_m = offset_m; plan.keys = &kspecs[0];
    d_out_rids_out.Allocate(std::max<uint64_t>(1ULL, ocap) * sizeof(uint32_t), state.device_id); out_count_out = 0ULL;
    const int32_t rc = TryDispatchSortMultiKeyExprFiltered(od, plan, any_ek ? &pptrs[0] : nullptr, d_filter_bits_or_null,
                                                           d_out_rids_out.As<uint32_t>(), &out_count_out, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL);
    return true;
}

} // namespace

namespace ops_detail {

bool TryExecuteTopNOverStoreScan(ExecRuntimeState &state, const ExecNode &topn_node, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &topn_node.phys_plan) || topn_node.kind != ExecNodeKind::TOP_N ||
        !topn_node.has_limit || topn_node.limit_val < 0LL || topn_node.orders.empty() ||
        topn_node.orders.size() > TENZZA_SORT_MAX_KEYS || topn_node.children.size() != 1u ||
        !topn_node.children[0] || state.forced_variant == "sort.v2_multi_key_gpu") return false;

    StoreScanProjFilterStack stack;
    if (!PeelStoreScanProjFilterStack(state, topn_node.children[0].get(), false, stack)) return false;
    const auto &mid_projs = stack.mid_projs; const ExecNode *mid_filter = stack.mid_filter, *scan_node = stack.scan_node;
    const StoreScanSource &src = stack.src; const auto &scan_out_specs = stack.scan_out_specs;
    const auto &base_specs = stack.base_specs; const auto &base_bindings = stack.base_bindings;
    const auto &base_bmap = stack.base_bind_to_slot;

    std::vector<std::vector<uint8_t>> mid_strict(mid_projs.size());
    for (size_t p = 0u; p < mid_projs.size(); ++p) mid_strict[p].assign(mid_projs[p]->expressions.size(), 0u);
    if (!mid_projs.empty()) {
        for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
            if (!topn_node.orders[k].expression) return false;
            MarkUncondProjRefs(*topn_node.orders[k].expression, stack.mid_bmaps[0], mid_strict[0]);
        }
        for (size_t p = 0u; p + 1u < mid_projs.size(); ++p)
            for (size_t i = 0u; i < mid_projs[p]->expressions.size(); ++i)
                if (mid_strict[p][i] && mid_projs[p]->expressions[i])
                    MarkUncondProjRefs(*mid_projs[p]->expressions[i], stack.mid_bmaps[p + 1u], mid_strict[p + 1u]);
    }

    std::vector<int> cur_slot(base_specs.size()); for (size_t i = 0u; i < base_specs.size(); ++i) cur_slot[i] = static_cast<int>(i);
    const vector<ColumnBinding> *cur_binds = &base_bindings; bool has_late_projs = false, has_throw_ord = false;
    for (size_t p = mid_projs.size(); p > 0u; --p) {
        const size_t pi = p - 1u; const ExecNode *mp = mid_projs[pi];
        std::unordered_map<uint64_t, size_t> pb;
        for (size_t i = 0u; i < cur_binds->size(); ++i) pb[PackBindingKey((*cur_binds)[i])] = i;
        std::vector<int> nxt(mp->expressions.size(), -1);
        for (size_t i = 0u; i < mp->expressions.size(); ++i) {
            if (!mp->expressions[i]) return false;
            const Expression &pe = *mp->expressions[i]; CheckNonBinaryCollationOrThrow(pe);
            bool pass = false; size_t sl = 0u;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && pe.Cast<BoundColumnRefExpression>().depth == 0) {
                auto it = pb.find(PackBindingKey(pe.Cast<BoundColumnRefExpression>().binding)); if (it != pb.end()) { sl = it->second; pass = true; }
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = pe.Cast<BoundReferenceExpression>().index; if (idx < cur_slot.size()) { sl = static_cast<size_t>(idx); pass = true; }
            }
            if (pass && cur_slot[sl] >= 0 && base_specs[static_cast<size_t>(cur_slot[sl])].logical_type == pe.return_type) nxt[i] = cur_slot[sl];
            else {
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe)) {
                    if (!mid_strict[pi][i] || pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe)) return false;
                    has_throw_ord = true;
                }
                has_late_projs = true;
            }
        }
        cur_slot = std::move(nxt); cur_binds = &mp->output_bindings;
        if (cur_slot.size() != cur_binds->size()) return false;
    }

    vector<unique_ptr<Expression>> iords; std::unordered_set<uint64_t> obinds; std::unordered_set<idx_t> orefs;
    bool bad_ref = false, ord_err_fn = false, any_expr_ord = false;
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        if (!topn_node.orders[i].expression) return false;
        unique_ptr<Expression> oe;
        if (!InlineNormalizeStoreExpr(stack, *topn_node.orders[i].expression, 256u, oe) ||
            !CollectExprRefsRecursive(*oe, obinds, orefs, bad_ref) || bad_ref || !orefs.empty()) return false;
        if (ExprContainsErrorFunction(*oe)) ord_err_fn = true;
        if (oe->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) any_expr_ord = true;
        else {
            auto bit = base_bmap.find(PackBindingKey(oe->Cast<BoundColumnRefExpression>().binding));
            if (bit == base_bmap.end() || base_specs[bit->second].logical_type != oe->return_type) any_expr_ord = true;
        }
        iords.push_back(std::move(oe));
    }
    std::vector<StoreColSpec> ospecs; vector<ColumnBinding> obinds_v; bool any_ord_rid = false;
    for (auto it = obinds.begin(); it != obinds.end(); ++it) {
        auto bit = base_bmap.find(*it); if (bit == base_bmap.end()) return false;
        if (base_specs[bit->second].is_row_id) any_ord_rid = true;
        ospecs.push_back(base_specs[bit->second]); obinds_v.push_back(base_bindings[bit->second]);
    }
    std::vector<StoreColSpec> final_specs;
    if (!has_late_projs) {
        const size_t nout = topn_node.projection_map.empty() ? cur_slot.size() : topn_node.projection_map.size();
        for (size_t i = 0u; i < nout; ++i) {
            const idx_t sc = topn_node.projection_map.empty() ? static_cast<idx_t>(i) : topn_node.projection_map[i];
            if (sc >= cur_slot.size() || cur_slot[sc] < 0) return false;
            final_specs.push_back(base_specs[static_cast<size_t>(cur_slot[sc])]);
        }
    } else for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) if (topn_node.projection_map[i] >= cur_slot.size()) return false;

    const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL) ? static_cast<uint64_t>(topn_node.offset_val) : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    auto ret_empty = [&]() -> bool {
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id); return true;
    };
    if (off >= src.total_rows || lim == 0ULL) return (has_throw_ord && src.total_rows > 0ULL) ? false : ret_empty();

    const SortV2FilteredApi &fapi = GetSortV2FilteredApi();
    const bool has_flt = (scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
                         !scan_node->expressions.empty() || (mid_filter != nullptr && !mid_filter->expressions.empty());
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;

    auto mat_winners = [&](const int32_t *rptr, const DeviceBuffer *rbuf, uint64_t cnt, const char *htag, DeviceTable &dst) -> bool {
        if (cnt == 0ULL) { dst = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id); return true; }
        if (!has_late_projs) {
            if (TryMaterializeTinyTzdbRowsToHostTable(state, src, final_specs, topn_node.output_types, topn_node.output_bindings, rptr, cnt, htag, dst)) return true;
            std::vector<DeviceColumn> fc;
            if (!MaterializeSelectedStoreColsOnGpu(state, src, final_specs, rptr, cnt, resident_refs, fc, rbuf)) return false;
            dst = DeviceTable(); dst.row_count = cnt; dst.device_id = state.device_id; dst.bindings = topn_node.output_bindings; dst.columns = std::move(fc);
            return true;
        }
        std::vector<DeviceColumn> bc;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, base_specs, rptr, cnt, resident_refs, bc, rbuf)) return false;
        DeviceTable st; st.row_count = cnt; st.device_id = state.device_id; st.bindings = base_bindings; st.columns = std::move(bc);
        for (size_t p = mid_projs.size(); p > 0u; --p) st = ExecuteWssProjWithInput(state, *mid_projs[p - 1u], std::move(st));
        if (!topn_node.projection_map.empty()) {
            DeviceTable m; m.row_count = st.row_count; m.device_id = state.device_id; m.bindings = topn_node.output_bindings;
            for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) m.columns.push_back(ShareColumn(st.columns[topn_node.projection_map[i]]));
            dst = std::move(m); return true;
        }
        st.bindings = topn_node.output_bindings; dst = std::move(st); return true;
    };

    // F9: RG Zone-Map Top-K Pruning
    const uint64_t tw = (lim <= 65536ULL && off <= 65536ULL - lim) ? (off + lim) : 0ULL;
    if (tw >= 1ULL && tw <= 65536ULL && !ord_err_fn && !has_throw_ord && !any_ord_rid &&
        (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") &&
        iords[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &o0cr = iords[0]->Cast<BoundColumnRefExpression>();
        auto o0it = (o0cr.depth == 0) ? base_bmap.find(PackBindingKey(o0cr.binding)) : base_bmap.end();
        if (o0it != base_bmap.end() && base_specs[o0it->second].logical_type == iords[0]->return_type) {
            const StoreColSpec &o0s = base_specs[o0it->second]; const PhysicalType o0p = o0s.logical_type.InternalType();
            const bool zm_ok = !o0s.is_row_id && !o0s.is_varchar &&
                (o0p == PhysicalType::BOOL || o0p == PhysicalType::INT8 || o0p == PhysicalType::INT16 || o0p == PhysicalType::INT32 ||
                 o0p == PhysicalType::INT64 || o0p == PhysicalType::UINT8 || o0p == PhysicalType::UINT16 || o0p == PhysicalType::UINT32 || o0p == PhysicalType::UINT64);
            if (zm_ok && ((src.tz && src.tz->rg_count() >= 2u) || (!has_flt && src.dt))) {
                const bool o0d = (topn_node.orders[0].type == OrderType::DESCENDING), o0nf = (topn_node.orders[0].null_order == OrderByNullType::NULLS_FIRST);
                std::vector<RowGroupInfo> rgs; size_t pre_pruned = 0u; bool ready = false, need_flt = false;
                std::vector<StoreColSpec> rg_fs; vector<ColumnBinding> rg_fb; vector<unique_ptr<Expression>> rg_fp; std::vector<uint8_t> rg_fu;
                if (!has_flt) {
                    if (src.tz) {
                        AppendAllTzdbRowGroups(*src.tz, rgs);
                        ready = (rgs.size() >= 2u) && RowGroupPruner::OrderRowGroupsForTopKTzdb(*src.tz, o0s.cidx, o0s.logical_type, o0d, o0nf, rgs);
                    } else if (src.dt) {
                        RowGroupCollectionView rv; std::vector<StorageIndex> ec; vector<StorageIndex> es; vector<LogicalType> et; RowGroupPruneResult apr;
                        if (rv.Init(state.exec_ctx.client, *src.dt, ec) && RowGroupPruner::PruneRowGroupsFromTableFiltersView(rv, nullptr, es, et, apr) &&
                            apr.surviving.size() >= 2u && RowGroupPruner::OrderRowGroupsForTopKView(rv, o0s.cidx, o0s.logical_type, o0d, o0nf, apr.surviving)) {
                            rgs = std::move(apr.surviving); ready = true;
                        }
                    }
                    if (ready) pre_pruned = pruner_helpers::PruneUnfilteredTopKRowGroupsByZoneMap(src.tz.get(), o0s.cidx, tw, o0d, o0nf, rgs);
                } else if (src.tz && CollectStoreScanFilterSpecsAndPreds(src, *scan_node, mid_filter, scan_out_specs, rg_fs, rg_fb, rg_fp, rg_fu)) {
                    for (size_t i = 0u; i < rg_fp.size(); ++i) if (rg_fp[i]) CheckNonBinaryCollationOrThrow(*rg_fp[i]);
                    if (rg_fp.empty()) {
                        AppendAllTzdbRowGroups(*src.tz, rgs);
                        if (rgs.size() >= 2u && RowGroupPruner::OrderRowGroupsForTopKTzdb(*src.tz, o0s.cidx, o0s.logical_type, o0d, o0nf, rgs)) {
                            pre_pruned = pruner_helpers::PruneUnfilteredTopKRowGroupsByZoneMap(src.tz.get(), o0s.cidx, tw, o0d, o0nf, rgs); ready = true;
                        }
                    } else {
                        RowGroupPruneResult zpr;
                        if (TryPruneTzdbRowGroupsFromGpuPreds(*src.tz, rg_fs, rg_fb, rg_fp, zpr)) {
                            if (zpr.surviving.empty()) {
                                if (zpr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(zpr.pruned_rgs));
                                SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                                return ret_empty();
                            }
                            rgs = std::move(zpr.surviving); pre_pruned = zpr.pruned_rgs;
                        } else AppendAllTzdbRowGroups(*src.tz, rgs);
                        ready = (rgs.size() >= 2u) && RowGroupPruner::OrderRowGroupsForTopKTzdb(*src.tz, o0s.cidx, o0s.logical_type, o0d, o0nf, rgs);
                        need_flt = true;
                    }
                }
                bool zm_sep = false;
                if (ready && rgs.size() >= 2u && rgs[0].has_order_minmax && rgs.back().has_order_minmax) {
                    const size_t ei = std::min<size_t>(rgs.size() / 8u, 7u), ti = (rgs.size() * 3u) / 4u;
                    if (rgs[ei].has_order_minmax && rgs[ti].has_order_minmax) zm_sep = o0d ? (rgs[ti].order_max < rgs[ei].order_min) : (rgs[ti].order_min > rgs[ei].order_max);
                }
                bool ord_warm = !ospecs.empty();
                for (size_t oi = 0u; ord_warm && oi < ospecs.size(); ++oi) {
                    TenzzaColKey ock{src.table_hash, src.total_rows, ospecs[oi].cidx, 0u}; TenzzaColumnStorageKind osk = TENZZA_STORAGE_FLAT;
                    if (!src.store || !MapStoreLayoutToStorageKind(src.store->has_col(ock), ospecs[oi].is_varchar, osk)) ord_warm = false;
                }
                if (ready && !rgs.empty() && !(ord_warm && (pre_pruned * 2u < rgs.size() + pre_pruned)) && (zm_sep || pre_pruned > rgs.size() / 4u)) {
                    auto run_topk = [&](const DeviceBuffer &cr, uint64_t cc, DeviceBuffer &wr, uint64_t &wc, bool &hk, bool &kn, int64_t &kv_v) -> bool {
                        hk = false; kn = false; kv_v = 0LL;
                        if (cc == 0ULL) { wr.Reset(); wc = 0ULL; return true; }
                        std::vector<DeviceColumn> oc; if (!MaterializeSelectedStoreColsOnGpu(state, src, ospecs, cr.As<int32_t>(), cc, resident_refs, oc, &cr)) return false;
                        DeviceTable oin; oin.row_count = cc; oin.device_id = state.device_id; oin.bindings = obinds_v; oin.columns = std::move(oc);
                        DeviceTable ktbl; ktbl.row_count = cc; ktbl.device_id = state.device_id; std::vector<TenzzaSortKeySpec> ksp;
                        EvalOrderKeySpecs(state, topn_node, iords, oin, ktbl, ksp);
                        std::vector<TenzzaColumnView> kvs; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kvs);
                        const uint64_t want = std::min<uint64_t>(tw, cc);
                        TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(ksp.size()); plan.stable_tiebreak = 1u; plan.has_limit = 1u; plan.limit_k = want; plan.keys = &ksp[0];
                        DeviceBuffer dpos(want * sizeof(uint32_t), state.device_id); uint64_t ocnt = 0ULL;
                        DispatchSortMultiKey(kd, plan, dpos.As<uint32_t>(), &ocnt, state.device_id); state.RecordKernelLaunch(1ULL);
                        if (ocnt == 0ULL) { wr.Reset(); wc = 0ULL; return true; }
                        MapLocalRowIdsThroughSelection(state, cr, cc, dpos, ocnt, wr, "TopNZoneMap:map_win_rids"); wc = ocnt;
                        if (ocnt >= tw) {
                            DeviceColumn kc = GatherColumn(ktbl.columns[0], dpos.As<int32_t>() + (tw - 1ULL), 1ULL, false, state.device_id);
                            Vector ov(kc.logical_type, 1); DownloadColumnToVector(kc, 0ULL, 1ULL, state.device_id, ov);
                            hk = pruner_helpers::ExtractTopKKeyInt64(ov.GetValue(0), kc.logical_type, kn, kv_v);
                        }
                        return true;
                    };
                    size_t loaded = 0u, upper = rgs.size(), bsz = 1u, bidx = 0u; const size_t init_rgs = rgs.size(), bail = need_flt ? 16u : 32u;
                    DeviceBuffer carry; uint64_t ccnt = 0ULL; bool rg_ok = true;
                    while (loaded < upper) {
                        if (pre_pruned == 0u && loaded >= bail && (upper - loaded) > bail) { rg_ok = false; break; }
                        const size_t nxt = std::min<size_t>(upper, loaded + bsz);
                        std::vector<RowGroupInfo> brgs(rgs.begin() + loaded, rgs.begin() + nxt);
                        DeviceBuffer brids; uint64_t bcnt = 0ULL;
                        if (!pruner_helpers::BuildRowIdsFromRowGroupsOnGpu(state, brgs, brids, bcnt)) { rg_ok = false; break; }
                        if (need_flt && bcnt > 0ULL) {
                            std::vector<StoreColSpec> afs; std::vector<size_t> asl;
                            for (size_t fi = 0u; fi < rg_fs.size(); ++fi) if (fi >= rg_fu.size() || rg_fu[fi]) { afs.push_back(rg_fs[fi]); asl.push_back(fi); }
                            std::vector<DeviceColumn> fc; if (!MaterializeSelectedStoreColsOnGpu(state, src, afs, brids.As<int32_t>(), bcnt, resident_refs, fc, &brids)) { rg_ok = false; break; }
                            DeviceTable ftbl; ftbl.row_count = bcnt; ftbl.device_id = state.device_id; ftbl.bindings = rg_fb; ftbl.columns.resize(rg_fs.size());
                            for (size_t fi = 0u; fi < rg_fs.size(); ++fi) { ftbl.columns[fi].logical_type = rg_fs[fi].logical_type; ftbl.columns[fi].dtype = rg_fs[fi].dtype; ftbl.columns[fi].row_count = bcnt; ftbl.columns[fi].device_id = state.device_id; }
                            for (size_t ai = 0u; ai < asl.size(); ++ai) ftbl.columns[asl[ai]] = std::move(fc[ai]);
                            DeviceColumn fpred;
                            try { fpred = EvaluateConjunctionOnGpu(state, ftbl, rg_fp, ExprLoweringSite::WHERE_FILTER); }
                            catch (const OutOfRangeException &) { rg_ok = false; break; } catch (const ConversionException &) { rg_ok = false; break; } catch (const InvalidInputException &) { rg_ok = false; break; }
                            DeviceBuffer spos; const uint64_t ss = SelectNonZeroRowIds(state, fpred, bcnt, spos, "TopNZoneMap:batch_filter_select");
                            if (ss == 0ULL) { bcnt = 0ULL; brids.Reset(); }
                            else if (ss < bcnt) { DeviceBuffer mp; MapLocalRowIdsThroughSelection(state, brids, bcnt, spos, ss, mp, "TopNZoneMap:batch_filter_map"); brids = std::move(mp); bcnt = ss; }
                        }
                        bool hk = false, kn = false; int64_t kv_v = 0LL;
                        if (bcnt > 0ULL) {
                            DeviceBuffer cr; uint64_t cc = 0ULL;
                            if (ccnt == 0ULL) { cr = std::move(brids); cc = bcnt; }
                            else {
                                cc = ccnt + bcnt; cr.Allocate(cc * sizeof(uint32_t), state.device_id);
                                const TenzzaColumnView lv = MakeU32FlatView(carry, ccnt), rv = MakeU32FlatView(brids, bcnt); TenzzaColumnView dv = MakeU32FlatView(cr, cc);
                                CheckPrimStatus(GetPrimitivesApi().elementwise_where(TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL, &dv, state.device_id), "TopNZoneMap:cat_carry_batch_rids");
                                state.RecordKernelLaunch(1ULL);
                            }
                            DeviceBuffer nc; uint64_t ncnt = 0ULL;
                            try { if (!run_topk(cr, cc, nc, ncnt, hk, kn, kv_v)) { rg_ok = false; break; } }
                            catch (const OutOfRangeException &) { rg_ok = false; break; } catch (const ConversionException &) { rg_ok = false; break; } catch (const InvalidInputException &) { rg_ok = false; break; }
                            carry = std::move(nc); ccnt = ncnt;
                        }
                        loaded = nxt; bsz = std::min<size_t>(bsz * 2u, 16u);
                        if (hk) while (upper > loaded && RowGroupPruner::CanTerminateTopKBeforeRowGroup(ccnt, tw, kn, kv_v, rgs[upper - 1u], o0d, o0nf)) --upper;
                        if (++bidx >= 3u && loaded < upper && (init_rgs - upper) * 4u < (init_rgs - loaded) && (upper - loaded) > 4u) { rg_ok = false; break; }
                    }
                    if (rg_ok) {
                        const size_t tp = pre_pruned + (rgs.size() - loaded); if (tp > 0u) AddStorageRgPruned(static_cast<int64_t>(tp));
                        if (src.tz) { SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind())); }
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                        if (ccnt <= off) { out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id); return true; }
                        const uint64_t fcnt = std::min<uint64_t>(lim, ccnt - off);
                        DeviceBuffer ds; const DeviceBuffer *fb = &carry;
                        if (off > 0ULL) {
                            DeviceBuffer seq = MakeArangeI32OnGpu(static_cast<int64_t>(off), fcnt, state.device_id);
                            MapLocalRowIdsThroughSelection(state, carry, ccnt, seq, fcnt, ds, "TopNZoneMap:slice_offset_rids");
                            state.RecordKernelLaunch(1ULL); fb = &ds;
                        }
                        return mat_winners(fb->As<int32_t>(), fb, fcnt, "TryExecuteTopNOverStoreScan:rg_topk_d2h", out_table);
                    }
                }
            }
        }
    }

    bool ord_vc = false, cold_over = false, all_res = !ospecs.empty();
    {
        const uint64_t bb = (has_flt && src.tz) ? EstimateCoordinatedStoreBudgetBytes() : 0ULL;
        uint64_t nb = (has_flt && src.tz) ? GetStoreResidentBytesSafe(src) : 0ULL;
        for (size_t i = 0u; i < ospecs.size(); ++i) {
            if (ospecs[i].is_varchar) ord_vc = true;
            if (ospecs[i].is_row_id) { all_res = false; continue; }
            TenzzaColKey ck{src.table_hash, src.total_rows, ospecs[i].cidx, 0u}; TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (!src.store || !MapStoreLayoutToStorageKind(src.store->has_col(ck), ospecs[i].is_varchar, sk)) {
                all_res = false;
                if (has_flt && src.tz && bb > 0ULL) {
                    const uint64_t eb = EstimateTzdbFullColGpuBytes(*src.tz, ospecs[i]);
                    nb = (eb <= std::numeric_limits<uint64_t>::max() - nb) ? (nb + eb) : std::numeric_limits<uint64_t>::max();
                    if (nb > bb) cold_over = true;
                }
            }
        }
    }

    const bool fusion_et = (topn_node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN);
    const bool es_avail = GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered();
    const bool try_flt_direct =
        has_flt && (fapi.Available() || es_avail) && !ord_err_fn && !any_ord_rid && !cold_over &&
        (ord_vc || ospecs.size() > 2u || src.total_rows > 250000000ULL ||
         (all_res && src.total_rows >= 131072ULL && off <= 65536ULL && lim <= 65536ULL - off) ||
         ((any_expr_ord || fusion_et) && es_avail));

    bool has_sel = false; DeviceBuffer d_surv, direct_bm; uint64_t surv = src.total_rows; DeviceColumn pred_col;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, mid_filter, scan_out_specs, resident_refs, has_sel,
                                            d_surv, surv, &pred_col, try_flt_direct, ord_vc, false, &direct_bm)) return false;

    if (try_flt_direct && has_sel && (!direct_bm.Empty() || (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL))) {
        const bool had_direct_bm = !direct_bm.Empty();
        DeviceBuffer fb = had_direct_bm ? std::move(direct_bm) : PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
        if (!had_direct_bm) state.RecordKernelLaunch(1ULL);
        uint64_t ps = 0ULL; const bool hpop = !fb.Empty() && TryCountBitmaskSetBitsOnGpu(state, fb, src.total_rows, ps);
        if (hpop && ps == 0ULL) return ret_empty();
        if (hpop && (off >= ps || lim == 0ULL)) return has_throw_ord ? false : ret_empty();

        const bool pref_comp = hpop && !ord_vc && !any_expr_ord && !fusion_et && ps <= 4194304ULL && ps * 16ULL < src.total_rows;
        std::vector<DeviceColumn> oic;
        if (!pref_comp && MaterializeSelectedStoreColsOnGpu(state, src, ospecs, nullptr, src.total_rows, resident_refs, oic)) {
            DeviceTable oit; oit.row_count = src.total_rows; oit.device_id = state.device_id; oit.bindings = obinds_v; oit.columns = std::move(oic);
            if ((any_expr_ord || fusion_et) && es_avail && !fb.Empty()) {
                DeviceBuffer er; uint64_t ec = 0ULL;
                if (TryDispatchInlineExprStoreTopN(state, topn_node, iords, oit, fb.As<uint64_t>(), lim, off, hpop ? ps : src.total_rows, er, ec))
                    return mat_winners(er.As<int32_t>(), &er, ec, "TryExecuteTopNOverStoreScan:expr_filtered_rids_d2h", out_table);
            }
            if (fapi.Available()) {
                DeviceTable ktbl; ktbl.row_count = src.total_rows; ktbl.device_id = state.device_id; std::vector<TenzzaSortKeySpec> ksp; bool kok = true;
                try { EvalOrderKeySpecs(state, topn_node, iords, oit, ktbl, ksp); }
                catch (const OutOfRangeException &) { kok = false; } catch (const ConversionException &) { kok = false; } catch (const InvalidInputException &) { kok = false; }
                if (kok) {
                    std::vector<TenzzaColumnView> kvs; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kvs);
                    const uint64_t ocap = std::min<uint64_t>(lim, src.total_rows - off);
                    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(ksp.size()); plan.stable_tiebreak = 1u; plan.has_limit = 1u; plan.limit_k = ocap; plan.offset_m = off; plan.keys = &ksp[0];
                    DeviceBuffer dr(ocap * sizeof(uint32_t), state.device_id); uint64_t oc = 0ULL;
                    if (fapi.multi_key_filtered(&kd, &plan, fb.As<uint64_t>(), dr.As<uint32_t>(), &oc, state.device_id) == TENZZA_SORT_OK) {
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL);
                        return mat_winners(dr.As<int32_t>(), &dr, oc, "TryExecuteTopNOverStoreScan:host_direct_rids_d2h", out_table);
                    }
                }
            }
        }
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!fb.Empty()) {
            d_surv.Allocate((hpop ? std::min<uint64_t>(ps, src.total_rows) : src.total_rows) * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(papi.select_nonzero(nullptr, fb.As<uint64_t>(), src.total_rows, d_surv.As<uint32_t>(), &surv, state.device_id),
                            "TryExecuteTopNOverStoreScan:fallback_select_nonzero_bits");
            state.RecordKernelLaunch(1ULL);
        } else { surv = SelectNonZeroRowIds(state, pred_col, src.total_rows, d_surv, "TryExecuteTopNOverStoreScan:fallback_select_nonzero"); }
        has_sel = (surv < src.total_rows);
    }

    if (surv == 0ULL) return ret_empty();
    if (off >= surv || lim == 0ULL) return has_throw_ord ? false : ret_empty();

    const bool zc_mask = has_sel && ord_vc && surv > 10000000ULL && !any_expr_ord &&
                         pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL && topn_node.orders.size() < TENZZA_SORT_MAX_KEYS;
    const bool use_rids = has_sel && !zc_mask;
    std::vector<DeviceColumn> oic;
    if (!MaterializeSelectedStoreColsOnGpu(state, src, ospecs, use_rids ? d_surv.As<int32_t>() : nullptr,
                                           use_rids ? surv : src.total_rows, resident_refs, oic, use_rids ? &d_surv : nullptr)) return false;
    DeviceTable oit; oit.row_count = use_rids ? surv : src.total_rows; oit.device_id = state.device_id; oit.bindings = obinds_v; oit.columns = std::move(oic);

    if ((any_expr_ord || fusion_et) && !zc_mask && !ord_err_fn && es_avail) {
        DeviceBuffer ep; uint64_t ec = 0ULL;
        if (TryDispatchInlineExprStoreTopN(state, topn_node, iords, oit, nullptr, lim, off, oit.row_count, ep, ec)) {
            if (ec == 0ULL) return mat_winners(nullptr, nullptr, 0ULL, "", out_table);
            DeviceBuffer dm; const int32_t *rp = ep.As<int32_t>(); const DeviceBuffer *rb = &ep;
            if (has_sel) { MapLocalRowIdsThroughSelection(state, d_surv, surv, ep, ec, dm, "TryExecuteTopNOverStoreScan:map_expr_rids"); rp = dm.As<int32_t>(); rb = &dm; }
            return mat_winners(rp, rb, ec, "TryExecuteTopNOverStoreScan:expr_rids_d2h", out_table);
        }
    }

    DeviceTable ktbl; ktbl.row_count = oit.row_count; ktbl.device_id = state.device_id; std::vector<TenzzaSortKeySpec> ksp;
    if (zc_mask) {
        TenzzaExprProgramDesc fp{}; fp.num_instructions = 4u; fp.output_reg = 3u; fp.output_dtype = TENZZA_DTYPE_U8; fp.num_inputs = 1u; fp.max_live_regs = 4u;
        SetJoinInstr(fp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(fp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U8, 1LL);
        SetJoinInstr(fp.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_U8, 0LL);
        SetJoinInstr(fp.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_U8);
        ktbl.columns.push_back(RunCompiledProgramOnGpu(state, fp, std::vector<const DeviceColumn *>(1u, &pred_col), LogicalType::UTINYINT));
        TenzzaSortKeySpec ks0{}; ks0.order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST; ksp.push_back(ks0);
    }
    EvalOrderKeySpecs(state, topn_node, iords, oit, ktbl, ksp);

    std::vector<TenzzaColumnView> kvs; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kvs);
    const uint64_t clim = std::min<uint64_t>(lim, surv - off);
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(ksp.size()); plan.stable_tiebreak = 1u; plan.has_limit = 1u; plan.limit_k = clim; plan.offset_m = off; plan.keys = &ksp[0];
    DeviceBuffer dpos(clim * sizeof(uint32_t), state.device_id); uint64_t ocnt = 0ULL;
    DispatchSortMultiKey(kd, plan, dpos.As<uint32_t>(), &ocnt, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL);

    DeviceBuffer dfinal; const int32_t *rptr = dpos.As<int32_t>(); const DeviceBuffer *rbuf = &dpos;
    if (use_rids && ocnt > 0ULL) { MapLocalRowIdsThroughSelection(state, d_surv, surv, dpos, ocnt, dfinal, "TryExecuteTopNOverStoreScan:map_rids"); rptr = dfinal.As<int32_t>(); rbuf = &dfinal; }
    return mat_winners(rptr, rbuf, ocnt, "TryExecuteTopNOverStoreScan:host_direct_rids2_d2h", out_table);
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
