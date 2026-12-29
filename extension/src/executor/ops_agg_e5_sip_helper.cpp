// SPDX-License-Identifier: Apache-2.0
// E5 whole-stage JIT SIP Bloom pushdown, checked-I128 routing, interleaved
// (PROJECTION | FILTER)* peeling, and zero-copy TransientDict key output helpers.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tokens; ZERO SC-08 hits.

#include "executor/ops_agg_e5_sip_helper.hpp"

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/operators/agg_sink.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows, uint64_t estimated_ndv, bool has_limit, uint32_t num_keys,
                                     uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap, uint64_t initial_floor);

namespace {

bool IsScalarSipDType(TenzzaDType dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL;
}
uint64_t E5EstimateFixedDTypeOutBytes(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return 2ULL;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: return 3ULL;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: return 5ULL;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: return 9ULL;
    case TENZZA_DTYPE_I128: return 17ULL;
    default: return 128ULL;
    }
}
} // namespace
bool IsCheckedWideAggInputType(const LogicalType &lt) { return ast_analysis::IsCheckedWideAggInputType(lt); }
bool IsPureCheckedWideSumAvgExtAggNode(const ExecNode &node) { return ast_analysis::IsPureCheckedWideSumAvgExtAggNode(node); }
DeviceColumn WrapLiftedDictKeyAsTransientDictOnGpu(ExecRuntimeState &state, DeviceColumn key_u32_col,
                                                   const LiftedDictKeyRestore &restore, uint64_t out_num_groups) {
    if (!restore.active) return key_u32_col;
    if (out_num_groups == 0ULL) {
        return AllocateDeviceColumn(restore.dict_values.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
    }
    if (restore.dict_card == 0u || restore.dict_values.offsets.Empty() || key_u32_col.dtype != TENZZA_DTYPE_U32 || key_u32_col.data.Empty()) {
        return RestoreLiftedDictKeyColumnOnGpu(state, std::move(key_u32_col), restore, out_num_groups);
    }
    DeviceColumn td; td.logical_type = restore.dict_values.logical_type; td.dtype = TENZZA_DTYPE_VARCHAR;
    td.row_count = out_num_groups; td.byte_count = restore.dict_values.byte_count;
    td.has_nulls = key_u32_col.has_nulls; td.device_id = state.device_id;
    td.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT; td.dict_cardinality = restore.dict_card;
    td.dict_is_canonical = true; td.dict_is_sorted_lex = false; td.data = restore.dict_values.data.Share();
    td.offsets = restore.dict_values.offsets.Share(); td.lengths = restore.dict_values.lengths.Share();
    if (!key_u32_col.has_nulls) {
        td.dict_codes = key_u32_col.data.Share();
    } else {
        DeviceColumn mapped_u32 = BuildMappedDictCodesOnGpu(state, key_u32_col, restore.dict_card, -1, false);
        td.dict_codes = mapped_u32.data.Share();
        if (!key_u32_col.valid_bits.Empty()) td.valid_bits = key_u32_col.valid_bits.Share();
    }
    if (!restore.dict_values.valid_bits.Empty()) { td.dict_valid_bits = restore.dict_values.valid_bits.Share(); td.has_nulls = true; }
    if (td.dict_cardinality > 0u && td.lengths.Empty() && !td.offsets.Empty()) {
        DeviceColumn tmp = ShareColumn(restore.dict_values); EnsureVarcharLengthsOnGpu(tmp, state.device_id); td.lengths = tmp.lengths.Share();
    }
    return td;
}
bool PeelInterleavedProjFilterChain(const ExecNode &agg_node, const std::vector<PreparedAggItem> &items,
                                    bool synthetic_count, PeeledProjFilterChain &out) {
    out = PeeledProjFilterChain();
    std::vector<uint8_t> has_val(items.size(), 0u);
    for (size_t a = 0u; a < items.size(); ++a) has_val[a] = items[a].has_value_col ? 1u : 0u;
    ast_analysis::PeeledProjFilterAst ast;
    if (!ast_analysis::PeelInterleavedProjFilterChainAst(agg_node, has_val, synthetic_count, ast)) return false;
    out.base_node = ast.base_node; out.proj_chain = std::move(ast.proj_chain); out.mid_filters = std::move(ast.mid_filters);
    out.inlined_keys = std::move(ast.inlined_keys); out.inlined_aggs = std::move(ast.inlined_aggs);
    out.peeled_preds = std::move(ast.peeled_preds); out.has_proj_below_filter = ast.has_proj_below_filter;
    return true;
}
bool FindMatchingActiveSipBloom(const ExecRuntimeState &state, const ExecNode &agg_node,
                                   const ExecNode *base_node, bool use_store_scan, const std::vector<size_t> &generic_base_col_indices,
                                   const std::vector<uint8_t> &key_is_plain, const std::vector<idx_t> &plain_key_slots,
                                   const std::vector<LogicalType> &base_types, const std::vector<TenzzaAggKeySpec> *key_specs_or_null,
                                   const DeviceTable *work_table_or_null, size_t &matched_bloom_idx_out, uint32_t &sip_work_col_idx_out) {
    matched_bloom_idx_out = 0u; sip_work_col_idx_out = 0u;
    if (state.active_sip_blooms.empty() || agg_node.groups.empty()) return false;
    const size_t num_keys = agg_node.groups.size();
    for (size_t bi = 0u; bi < state.active_sip_blooms.size(); ++bi) {
        const ActiveSipBloomBinding &entry = state.active_sip_blooms[bi];
        if (entry.applied || entry.bloom == nullptr || !IsScalarSipDType(entry.key_dtype)) continue;
        for (size_t k = 0u; k < num_keys; ++k) {
            if (k >= key_is_plain.size() || key_is_plain[k] == 0u || k >= plain_key_slots.size()) continue;
            bool match = (k < agg_node.output_bindings.size() && PackBindingKey(agg_node.output_bindings[k]) == entry.probe_binding_key);
            if (!match && agg_node.groups[k] && agg_node.groups[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = agg_node.groups[k]->Cast<BoundColumnRefExpression>();
                match = (cr.depth == 0 && PackBindingKey(cr.binding) == entry.probe_binding_key);
            }
            if (!match && !use_store_scan && base_node != nullptr && plain_key_slots[k] < generic_base_col_indices.size()) {
                const size_t src_c = generic_base_col_indices[plain_key_slots[k]];
                match = (src_c < base_node->output_bindings.size() && PackBindingKey(base_node->output_bindings[src_c]) == entry.probe_binding_key);
            }
            if (!match) continue;
            if (work_table_or_null != nullptr && key_specs_or_null != nullptr) {
                if (k >= key_specs_or_null->size()) continue;
                const uint32_t widx = (*key_specs_or_null)[k].col_idx;
                if (widx >= work_table_or_null->columns.size()) continue;
                const DeviceColumn &wcol = work_table_or_null->columns[widx];
                if (wcol.IsIndexedStoreRef() || (wcol.storage_kind != TENZZA_STORAGE_FLAT &&
                     wcol.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) || wcol.dtype != entry.key_dtype) { continue; }
                matched_bloom_idx_out = bi; sip_work_col_idx_out = widx;
                return true;
            }
            const idx_t slot = plain_key_slots[k]; TenzzaDType kdt = TENZZA_DTYPE_I64;
            if (slot < base_types.size() && TryMapLogicalTypeToBridgeDType(base_types[slot], kdt) && kdt == entry.key_dtype) {
                matched_bloom_idx_out = bi; sip_work_col_idx_out = 0u;
                return true;
            }
        }
    }
    return false;
}
bool RunFusedE5AggWithRetry(ExecRuntimeState &state, const DeviceTable &work_table, const std::vector<TenzzaAggKeySpec> &key_specs,
                            const std::vector<TenzzaAggSpec> &agg_specs, const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TenzzaDType> &out_agg_dtypes, const std::vector<uint64_t> &out_agg_varchar_caps, int32_t variant_hint,
                            const GroupedAggExecOptions *opts_or_null, const TenzzaAggFusedExprInput *fused_expr_or_null,
                            const std::vector<LogicalType> *fused_key_types_or_null, const std::vector<TenzzaDType> *fused_key_dtypes_or_null,
                            const E5FusedSipDispatchOptions &e5_opts, std::vector<DeviceColumn> &out_key_cols,
                            std::vector<DeviceColumn> &out_agg_cols, TenzzaAggResultDesc &final_res, bool *sip_applied_out, bool *unsupported_out) {
    if (sip_applied_out != nullptr) *sip_applied_out = false;
    if (unsupported_out != nullptr) *unsupported_out = false;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFused()) {
        if (unsupported_out != nullptr) *unsupported_out = true;
        return false;
    }
    const GroupedAggExecOptions default_opts; const GroupedAggExecOptions &opts = opts_or_null ? *opts_or_null : default_opts;
    std::vector<uint8_t> nonkey_col(work_table.columns.size(), 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        const bool has_inline_a = (fused_expr_or_null != nullptr && fused_expr_or_null->agg_progs_or_null != nullptr &&
             fused_expr_or_null->agg_progs_or_null[a] != nullptr) ||
            (agg_specs[a].has_expr_input != 0u && agg_specs[a].expr_input_or_null != nullptr);
        if (!has_inline_a && agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR && agg_specs[a].value_col_idx < nonkey_col.size()) {
            nonkey_col[agg_specs[a].value_col_idx] = 1u;
        }
    }
    for (size_t a = 0u; a < out_agg_dtypes.size(); ++a) {
        if (IsNativeNestedDType(out_agg_dtypes[a])) {
            if (unsupported_out != nullptr) *unsupported_out = true;
            return false;
        }
    }
    std::vector<DeviceColumn> mat_holders(work_table.columns.size());
    std::vector<const DeviceColumn *> eff_cols(work_table.columns.size(), nullptr); std::vector<TenzzaColumnView> work_views;
    work_views.reserve(work_table.columns.size()); bool has_transient_dict_key = false;
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        const DeviceColumn &col = work_table.columns[c];
        if (col.IsNativeNested()) {
            if (unsupported_out != nullptr) *unsupported_out = true;
            return false;
        }
        if (col.IsTransientDict()) {
            // Preserve canonical transient dict keys on compact dict codes across tiers
            // (with clean flat materialization fallback on TENZZA_AGG_ERR_UNSUPPORTED below).
            if (nonkey_col[c] != 0u) {
                mat_holders[c] = MaterializeTransientDictToFlatOnGpu(col, state.device_id); eff_cols[c] = &mat_holders[c];
                work_views.push_back(mat_holders[c].MakeView());
            } else if (!col.dict_is_canonical || !col.dict_valid_bits.Empty()) {
                DeviceColumn canon = CanonicalizeTransientDictOnGpu(col, state.device_id);
                if (canon.IsTransientDict() && canon.dict_is_canonical && canon.dict_valid_bits.Empty()) {
                    mat_holders[c] = std::move(canon); has_transient_dict_key = true;
                } else { mat_holders[c] = MaterializeTransientDictToFlatOnGpu(canon, state.device_id); }
                eff_cols[c] = &mat_holders[c]; work_views.push_back(mat_holders[c].MakeView());
            } else { eff_cols[c] = &col; work_views.push_back(col.MakeView()); has_transient_dict_key = true; }
        } else if (col.IsIndexedStoreRef() && (fused_expr_or_null != nullptr || nonkey_col[c] != 0u || !col.CanUseIndexedFlexStr())) {
            mat_holders[c] = MaterializeStoreRefToFlatOnGpu(col, state.device_id); eff_cols[c] = &mat_holders[c];
            work_views.push_back(mat_holders[c].MakeView());
        } else { eff_cols[c] = &col; work_views.push_back(col.MakeViewAllowIndexed()); }
    }
    TenzzaTableDesc work_desc{};
    work_desc.num_cols = static_cast<uint32_t>(work_views.size()); work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0]; int32_t eff_variant_hint = variant_hint;
    if (key_specs.empty() && eff_variant_hint != TENZZA_AGG_VARIANT_AUTO && eff_variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE) {
        eff_variant_hint = TENZZA_AGG_VARIANT_AUTO;
    }
    const bool eff_has_limit = opts.has_limit && !agg_sink_detail::IsAggTier1Base(state);
    TenzzaAggPlanDesc plan{};
    plan.variant_hint = eff_variant_hint; plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size()); plan.has_limit = eff_has_limit ? 1u : 0u;
    plan.limit_k = eff_has_limit ? opts.limit_k : 0ULL; plan.offset_m = eff_has_limit ? opts.offset_m : 0ULL;
    plan.order_by_agg_idx = eff_has_limit ? opts.order_by_agg_idx : std::numeric_limits<uint32_t>::max();
    plan.order_desc = (eff_has_limit && opts.order_desc) ? 1u : 0u; plan._pad[0] = eff_has_limit ? opts.sec_tiebreak_flags : 0u;
    plan._pad[1] = eff_has_limit ? opts.sec_tiebreak_key_idx : 0u;
    plan.d_global_filter_bitmask_or_null = work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0]; plan.aggs = agg_specs.empty() ? nullptr : &agg_specs[0];
    const uint64_t eff_input_rows = (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count) ? work_table.filter_surviving_count : work_table.row_count;
    const uint64_t max_possible_groups = (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_input_rows);
    const bool limit_bounds_output = eff_has_limit && opts.limit_k > 0ULL &&
        (eff_variant_hint == TENZZA_AGG_VARIANT_AUTO || eff_variant_hint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK ||
         eff_variant_hint == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT);
    bool all_fixed_out = true; uint64_t out_bpg = 0ULL;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const bool has_inline_k = (fused_expr_or_null != nullptr && fused_expr_or_null->key_progs_or_null != nullptr &&
             fused_expr_or_null->key_progs_or_null[k] != nullptr);
        const TenzzaDType kdt = has_inline_k ? ((fused_key_dtypes_or_null != nullptr && k < fused_key_dtypes_or_null->size())
                       ? (*fused_key_dtypes_or_null)[k] : static_cast<TenzzaDType>(
                             fused_expr_or_null->key_progs_or_null[k]->output_dtype)) : eff_cols[key_specs[k].col_idx]->dtype;
        if (kdt == TENZZA_DTYPE_VARCHAR) all_fixed_out = false;
        out_bpg += E5EstimateFixedDTypeOutBytes(kdt);
    }
    for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
        if (out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR) all_fixed_out = false;
        out_bpg += E5EstimateFixedDTypeOutBytes(out_agg_dtypes[a]);
    }
    if (plan.num_keys && !limit_bounds_output && all_fixed_out && out_bpg && state.forced_variant.empty() &&
        eff_input_rows >
            QueryLiveArbitratorHeadroomBytes(state.device_id) / 2 / out_bpg) return false;
    uint64_t cap_groups = 1ULL;
    if (plan.num_keys > 0u) {
        if (limit_bounds_output) {
            cap_groups = std::min<uint64_t>(max_possible_groups, opts.limit_k);
        } else {
            const uint64_t def_cap = (eff_input_rows >= 10000000ULL && all_fixed_out) ? 6291456ULL
                    : ((eff_input_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL);
            cap_groups = ComputeSafeHighCardGroupCap(state.device_id, eff_input_rows, opts.estimated_ndv, eff_has_limit,
                                                     plan.num_keys, plan.num_aggs, all_fixed_out, out_bpg, def_cap, 64ULL);
        }
    }
    if (plan.num_keys > 0u && eff_input_rows >= 262144ULL && plan.partition_bits == 0u) {
        const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
        if (hw.unified_memory || hw.l2_cache_bytes <= (32ULL << 20)) {
            const uint64_t est_g = (opts.estimated_ndv > 0ULL) ? opts.estimated_ndv : cap_groups;
            const uint32_t slot_b = static_cast<uint32_t>(std::max<uint64_t>(24ULL, out_bpg + 16ULL));
            if (ShouldUseL2RadixAgg(hw, est_g, slot_b)) plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, est_g, slot_b, 4u, 8u);
        }
    }
    const ::TenzzaJoinBloomFilterHandle *active_sip = e5_opts.sip_bloom_or_null;
    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL, kInitVarcharCap = 256ULL << 20; uint64_t varchar_out_boost = 1ULL;
    bool saw_any_out_varchar = false;
    std::vector<uint64_t> min_key_vcaps, min_agg_vcaps;
    TenzzaAggFusedExprInput empty_fused{};
    const TenzzaAggFusedExprInput *eff_fused_ptr = (fused_expr_or_null != nullptr) ? fused_expr_or_null
            : (e5_opts.prefer_e5_fused_api ? &empty_fused : nullptr);
    for (int attempt = 0; attempt < 24; ++attempt) {
        plan.ndv_hint = (attempt > 0) ? cap_groups : ((opts.estimated_ndv > 0ULL)
                                   ? std::min<uint64_t>(max_possible_groups, opts.estimated_ndv) : 0ULL);
        auto compute_vcap = [&](const DeviceColumn *src_col, uint64_t explicit_cap, uint64_t min_hint) -> uint64_t {
            const bool has_exact = (src_col != nullptr && !src_col->IsStoreRef() && !src_col->IsTransientDict() && src_col->byte_count > 0ULL);
            uint64_t est = (cap_groups <= kMaxFlatVarcharCap / 128ULL) ? std::max<uint64_t>(1048576ULL, cap_groups * 128ULL) : kMaxFlatVarcharCap;
            const uint64_t boost_cap = (varchar_out_boost <= kMaxFlatVarcharCap / kInitVarcharCap)
                                           ? (kInitVarcharCap * varchar_out_boost) : kMaxFlatVarcharCap;
            if (varchar_out_boost == 1ULL) {
                if (est > kInitVarcharCap) est = kInitVarcharCap;
            } else {
                const uint64_t scaled = (est <= kMaxFlatVarcharCap / varchar_out_boost) ? (est * varchar_out_boost) : kMaxFlatVarcharCap;
                est = std::min<uint64_t>(scaled, boost_cap);
            }
            uint64_t out_c = std::max<uint64_t>(16ULL, std::min<uint64_t>(kMaxFlatVarcharCap, est));
            if (has_exact) {
                const uint64_t ex = std::max<uint64_t>(16ULL, (explicit_cap > 0ULL) ? explicit_cap : src_col->byte_count);
                if (varchar_out_boost >= 64ULL || (!limit_bounds_output && ex <= kInitVarcharCap)) {
                    out_c = std::min<uint64_t>(kMaxFlatVarcharCap, ex);
                } else {
                    out_c = std::max<uint64_t>(16ULL, std::min<uint64_t>(ex, est));
                }
            }
            if (min_hint > out_c) out_c = std::min<uint64_t>(kMaxFlatVarcharCap, min_hint);
            return out_c;
        };
        bool any_out_varchar = false; uint64_t max_vcap = 0ULL; out_key_cols.clear(); std::vector<TenzzaColumnView> out_key_views;
        out_key_cols.reserve(plan.num_keys); out_key_views.reserve(plan.num_keys);
        for (uint32_t k = 0u; k < plan.num_keys; ++k) {
            const bool has_inline_k = (fused_expr_or_null != nullptr && fused_expr_or_null->key_progs_or_null != nullptr &&
                 fused_expr_or_null->key_progs_or_null[k] != nullptr);
            if (has_inline_k) {
                const LogicalType &kl = (fused_key_types_or_null && k < fused_key_types_or_null->size())
                        ? (*fused_key_types_or_null)[k] : LogicalType::BIGINT;
                const TenzzaDType kd = (fused_key_dtypes_or_null && k < fused_key_dtypes_or_null->size())
                        ? (*fused_key_dtypes_or_null)[k] : static_cast<TenzzaDType>(fused_expr_or_null->key_progs_or_null[k]->output_dtype);
                out_key_cols.push_back(AllocateDeviceColumn(kl, kd, cap_groups, 0ULL, true, state.device_id));
            } else {
                const DeviceColumn &sk = *eff_cols[key_specs[k].col_idx]; uint64_t vc = 0ULL;
                if (sk.dtype == TENZZA_DTYPE_VARCHAR) {
                    const uint64_t mh = (k < min_key_vcaps.size()) ? min_key_vcaps[k] : 0ULL;
                    any_out_varchar = true; vc = compute_vcap(&sk, 0ULL, mh); max_vcap = std::max<uint64_t>(max_vcap, vc);
                }
                out_key_cols.push_back(AllocateDeviceColumn(sk.logical_type, sk.dtype, cap_groups, vc, true, state.device_id));
            }
            out_key_views.push_back(out_key_cols.back().MakeMutableView());
        }
        out_agg_cols.clear(); std::vector<TenzzaColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs); out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            uint64_t avc = 0ULL;
            if (out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR) {
                any_out_varchar = true;
                const bool has_inline_a = (fused_expr_or_null != nullptr && fused_expr_or_null->agg_progs_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null[a] != nullptr);
                const DeviceColumn *sa = (!has_inline_a && agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                     agg_specs[a].value_col_idx < eff_cols.size()) ? eff_cols[agg_specs[a].value_col_idx] : nullptr;
                const uint64_t mh = (a < min_agg_vcaps.size()) ? min_agg_vcaps[a] : 0ULL;
                avc = compute_vcap(sa, out_agg_varchar_caps[a], mh); max_vcap = std::max<uint64_t>(max_vcap, avc);
            }
            out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a], cap_groups, avc, true, state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }
        std::vector<uint64_t> alloc_kvc(out_key_views.size(), 0ULL), alloc_avc(out_agg_views.size(), 0ULL);
        for (size_t k = 0u; k < out_key_views.size(); ++k) alloc_kvc[k] = out_key_views[k].byte_count;
        for (size_t a = 0u; a < out_agg_views.size(); ++a) alloc_avc[a] = out_agg_views[a].byte_count;
        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups; final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0]; const bool using_sip = (active_sip != nullptr);
        const int32_t rc = using_sip ? DispatchAggEvalFusedSip(work_desc, plan, eff_fused_ptr, active_sip,
                                          e5_opts.sip_key_col_idx, final_res, state.device_id) : ((eff_fused_ptr != nullptr)
                       ? api.agg_eval_fused(&work_desc, &plan, eff_fused_ptr, &final_res, state.device_id)
                       : api.agg_eval(&work_desc, &plan, &final_res, state.device_id));
        if (any_out_varchar) saw_any_out_varchar = true;
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            bool any_hint_grown = false;
            auto apply_hints = [&](const std::vector<TenzzaColumnView> &views, const std::vector<uint64_t> &alloc_caps,
                                   std::vector<uint64_t> &min_caps) -> bool {
                if (min_caps.size() < views.size()) min_caps.resize(views.size(), 0ULL);
                for (size_t i = 0u; i < views.size() && i < alloc_caps.size(); ++i) {
                    if (views[i].dtype != TENZZA_DTYPE_VARCHAR) continue;
                    const uint64_t rep_c = views[i].byte_count;
                    if (rep_c > alloc_caps[i]) {
                        if (rep_c > kMaxFlatVarcharCap) return false;
                        const uint64_t headroom = rep_c / 8ULL;
                        const uint64_t target = (rep_c <= kMaxFlatVarcharCap - headroom) ? (rep_c + headroom) : kMaxFlatVarcharCap;
                        const uint64_t clamped = std::min<uint64_t>(kMaxFlatVarcharCap, std::max<uint64_t>(4096ULL, target));
                        if (clamped > min_caps[i]) { min_caps[i] = clamped; any_hint_grown = true; }
                    }
                }
                return true;
            };
            if (!apply_hints(out_key_views, alloc_kvc, min_key_vcaps) ||
                !apply_hints(out_agg_views, alloc_avc, min_agg_vcaps)) {
                throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit capacity");
            }
            if (any_hint_grown) {
                out_key_cols.clear(); out_agg_cols.clear();
                if (final_res.out_num_groups > cap_groups) {
                    uint64_t nc = std::max<uint64_t>(agg_sink_detail::SaturatingMulU64(cap_groups, 2ULL), final_res.out_num_groups);
                    if (nc > max_possible_groups) nc = max_possible_groups;
                    if (nc > cap_groups) cap_groups = nc;
                }
                continue;
            }
            if (any_out_varchar && ((final_res.out_num_groups > 0ULL && final_res.out_num_groups <= cap_groups) || limit_bounds_output)) {
                if (max_vcap < kMaxFlatVarcharCap && varchar_out_boost < 4096ULL) { out_key_cols.clear(); out_agg_cols.clear(); varchar_out_boost *= 2ULL; continue; }
                throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit capacity");
            }
            uint64_t next_cap = std::max<uint64_t>(agg_sink_detail::SaturatingMulU64(cap_groups, 2ULL), final_res.out_num_groups);
            if (next_cap <= cap_groups) next_cap = cap_groups + 1024ULL;
            if (next_cap > max_possible_groups) next_cap = max_possible_groups;
            if (next_cap <= cap_groups) {
                if (any_out_varchar && max_vcap < kMaxFlatVarcharCap && varchar_out_boost < 4096ULL) {
                    out_key_cols.clear(); out_agg_cols.clear(); varchar_out_boost *= 2ULL; continue;
                }
                if (any_out_varchar) {
                    throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output buffer too small");
                }
                ThrowOnAggStatus(rc);
            }
            // Release the failed attempt before sizing the next one. A fused
            // retry must leave room for the hash table and its referenced input.
            out_key_cols.clear(); out_agg_cols.clear();
            if (all_fixed_out && out_bpg && state.forced_variant.empty() &&
                next_cap > QueryLiveArbitratorHeadroomBytes(state.device_id) / 2 / out_bpg) return false;
            cap_groups = next_cap;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED) {
            if (using_sip) {
                active_sip = nullptr;
                if (e5_opts.sip_only_entry) {
                    if (unsupported_out != nullptr) *unsupported_out = true;
                    return false;
                }
                continue;
            }
            if (has_transient_dict_key) {
                for (size_t c = 0u; c < work_table.columns.size(); ++c) {
                    if (eff_cols[c] != nullptr && eff_cols[c]->IsTransientDict()) {
                        mat_holders[c] = MaterializeTransientDictToFlatOnGpu(*eff_cols[c], state.device_id);
                        eff_cols[c] = &mat_holders[c]; work_views[c] = mat_holders[c].MakeView();
                    }
                }
                has_transient_dict_key = false;
                continue;
            }
            if (unsupported_out != nullptr) *unsupported_out = true;
            return false;
        }
        if (rc != TENZZA_AGG_OK) ThrowOnAggStatus(rc);
        if (using_sip && sip_applied_out != nullptr) *sip_applied_out = true;
        const uint64_t out_n = final_res.out_num_groups;
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            out_key_cols[k].row_count = out_n; out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
            if (out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
        }
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_n; out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
        }
        if (state.profiler != nullptr) state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, out_n);
        if (final_res.spill_triggered != 0u) state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        agg_sink_detail::RecordExecutedAggVariantCode(state, final_res.executed_variant);
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (saw_any_out_varchar) {
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded maximum resize attempts");
    }
    ThrowOnAggStatus(TENZZA_AGG_ERR_BUFFER_TOO_SMALL);
    return false;
}
} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
