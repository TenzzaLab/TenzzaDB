// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Fused expression diagnostics: MITNAR-1.0, TenzzaLab 2026.
// Inline E3/E5/AggTinyAlu bytecode fused filter/key/aggregate expression aggregation (F1/F2).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering;
// Planner-selected AotTemplateId::AggTinyAlu C ABI steering via TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS.

#include "executor/expr_eval.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_e5_sip_helper.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/scan_source.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_rg_tristate_prune.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

using ast_analysis::InlineE3SlotProgram;

// The aggregate ABI has one overflow status for both the accumulator and
// its inputs. Only on failure, let the expression VM report conversion
// errors from the same bytecode on the same selected rows. No SQL rebind
// or aggregate retry is needed to diagnose an invalid cast.
void DiagnoseFusedConversions(ExecRuntimeState &state, const DeviceTable &base,
                              const InlineE3SlotProgram &filter,
                              const std::vector<InlineE3SlotProgram> &keys,
                              const std::vector<InlineE3SlotProgram> &values) {
    auto has_cast = [](const InlineE3SlotProgram &slot) {
        for (uint16_t pc = 0; slot.active && pc < slot.program.num_instructions; ++pc) {
            const auto op = slot.program.instructions[pc].opcode;
            if (op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) return true;
        }
        return false;
    };
    const bool check_args = std::any_of(keys.begin(), keys.end(), has_cast) ||
                            std::any_of(values.begin(), values.end(), has_cast);
    if (!check_args && !has_cast(filter)) return;
    DeviceTable rows;
    rows.device_id = state.device_id;
    rows.row_count = base.row_count;
    ShareFilterBitmaskMeta(base, rows);
    std::vector<idx_t> remap(base.columns.size(), DConstants::INVALID_INDEX);
    auto bind = [&](const InlineE3SlotProgram &slot) {
        for (auto idx : slot.input_base_slots) {
            if (remap[idx] != DConstants::INVALID_INDEX) continue;
            remap[idx] = rows.columns.size();
            rows.columns.push_back(ShareColumn(base.columns[idx]));
        }
    };
    if (filter.active) bind(filter);
    for (const auto &slot : keys) if (has_cast(slot)) bind(slot);
    for (const auto &slot : values) if (has_cast(slot)) bind(slot);
    EnsureCompactedOnGpu(rows, state.device_id);
    auto evaluate = [&](const InlineE3SlotProgram &slot) {
        std::vector<const DeviceColumn *> inputs;
        for (auto idx : slot.input_base_slots) inputs.push_back(&rows.columns[remap[idx]]);
        return RunCompiledProgramOnGpu(state, slot.program, inputs, slot.out_logical_type);
    };
    if (filter.active && rows.row_count) {
        DeviceColumn selected = evaluate(filter);
        if (!check_args) return;
        rows.filter_bitmask = PackBoolColumnToBitmaskOnGpu(selected, state.device_id);
        rows.has_filter_bitmask = true;
        EnsureCompactedOnGpu(rows, state.device_id);
    }
    if (!rows.row_count) return;
    for (const auto &slot : keys) if (has_cast(slot)) evaluate(slot);
    for (const auto &slot : values) if (has_cast(slot)) evaluate(slot);
}

void MarkActiveBaseSlots(const InlineE3SlotProgram *filt, const std::vector<InlineE3SlotProgram> &kprogs,
                         const std::vector<idx_t> &pkslots, const std::vector<PreparedAggItem> &items,
                         const std::vector<InlineE3SlotProgram> &aprogs, const std::vector<idx_t> &paslots,
                         std::vector<uint8_t> &needed) {
    auto mark_prog = [&](const InlineE3SlotProgram &sp) { for (size_t i = 0u; i < sp.input_base_slots.size(); ++i) needed[sp.input_base_slots[i]] = 1u; };
    if (filt && filt->active) mark_prog(*filt);
    for (size_t k = 0u; k < kprogs.size(); ++k) { if (kprogs[k].active) mark_prog(kprogs[k]); else needed[pkslots[k]] = 1u; }
    for (size_t a = 0u; a < items.size(); ++a) { if (!items[a].has_value_col) continue; if (aprogs[a].active) mark_prog(aprogs[a]); else needed[paslots[a]] = 1u; }
}

#ifdef TENZZA_PACKED_VARCHAR_130
void BuildZoneMapBitmaskOnTable(const StoreScanSource &store_src, const RowGroupPruneResult &zm_pr,
                                int32_t device_id, DeviceTable &base_table) {
    std::vector<std::pair<uint64_t, uint64_t>> spans; spans.reserve(zm_pr.surviving.size());
    for (size_t ri = 0u; ri < zm_pr.surviving.size(); ++ri)
        spans.push_back(std::make_pair(zm_pr.surviving[ri].row_start, static_cast<uint64_t>(zm_pr.surviving[ri].row_count)));
    base_table.filter_bitmask = pruner_helpers::BuildCompactSpanBitmaskOnGpu(spans, store_src.total_rows, device_id);
    base_table.has_filter_bitmask = true; base_table.has_filter_surviving_count = true;
    base_table.filter_surviving_count = zm_pr.surviving_rows;
}
#endif

} // namespace

namespace ops_detail {

bool ExecuteVerifiedBitmaskDistinctAgg(ExecRuntimeState &state, const DeviceTable &wt, const std::vector<TenzzaAggKeySpec> &ks, const std::vector<TenzzaAggSpec> &as, const std::vector<LogicalType> &okt, const std::vector<LogicalType> &oat, const std::vector<TenzzaDType> &oad, const std::vector<TenzzaBitmaskDistinctHint> &hints, uint64_t ndv, std::vector<DeviceColumn> &okc, std::vector<DeviceColumn> &oac, TenzzaAggResultDesc &res);

bool ExecuteFusedExprAggregate(ExecRuntimeState &state, const ExecNode &node,
                                  const GroupedAggExecOptions *override_opts,
                                  CapturedAggWorkTable *captured_work_out, DeviceTable &out_table,
                                  DeviceTable *fallback_child_table_out) {
    if (agg_sink_detail::IsAggTier1Base(state, &node.phys_plan)) return false;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFused() || node.children.size() != 1u || !node.children[0]) return false;

    const size_t num_keys = node.groups.size(), num_aggs = node.expressions.size();
    const bool synthetic_count = (num_aggs == 0u);
    const size_t eff_num_aggs = synthetic_count ? 1u : num_aggs;
    if (num_keys > TENZZA_AGG_MAX_KEYS || eff_num_aggs > TENZZA_AGG_MAX_AGGS ||
        node.output_bindings.size() != num_keys + num_aggs || node.output_types.size() != num_keys + num_aggs) return false;

    int32_t variant_hint = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) {
        if (num_keys == 0u && state.forced_variant == "agg.a0_tree_rle") variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        else if (num_keys > 0u && state.forced_variant == "agg.a4_global_hash") variant_hint = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        else if (num_keys > 0u && state.forced_variant == "agg.a7_bloom_topk" && override_opts && override_opts->has_limit &&
                 override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()) variant_hint = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
        else return false;
    }

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!node.groups[k]) return false;
        CheckNonBinaryCollationOrThrow(*node.groups[k]);
        if (node.groups[k]->return_type.id() == LogicalTypeId::INTERVAL || node.output_types[k].id() == LogicalTypeId::INTERVAL ||
            node.groups[k]->IsVolatile() || node.groups[k]->HasSubquery() || ExprContainsErrorFunction(*node.groups[k])) return false;
    }
    if (override_opts && override_opts->has_limit &&
        (((override_opts->sec_tiebreak_flags & 0x01u) != 0u && override_opts->sec_tiebreak_key_idx < num_keys &&
          node.groups[override_opts->sec_tiebreak_key_idx]->return_type.id() == LogicalTypeId::TIME_TZ) ||
         (override_opts->order_by_agg_idx < num_aggs && node.expressions[override_opts->order_by_agg_idx] &&
          node.expressions[override_opts->order_by_agg_idx]->return_type.id() == LogicalTypeId::TIME_TZ))) return false;

    std::vector<PreparedAggItem> items; items.reserve(eff_num_aggs);
    bool any_distinct = false, any_var = false, any_checked_i128 = false;
    if (synthetic_count) {
        PreparedAggItem d; d.agg_op = TENZZA_AGG_OP_COUNT_STAR; d.return_type = LogicalType::BIGINT; d.kernel_out_dtype = TENZZA_DTYPE_I64;
        items.push_back(std::move(d));
    } else {
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (!node.expressions[a] || node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return false;
            const auto &agg = node.expressions[a]->Cast<BoundAggregateExpression>();
            CheckNonBinaryCollationOrThrow(agg);
            if ((agg.order_bys && !agg.order_bys->orders.empty()) || agg.filter) return false;
            PreparedAggItem item;
            if (!agg_sink_detail::ParseStandardAggOp(agg, true, true, item)) return false;
            if (item.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_distinct = true;
            if (item.agg_op == TENZZA_AGG_OP_VAR_SAMP || item.agg_op == TENZZA_AGG_OP_VAR_POP ||
                item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP || item.agg_op == TENZZA_AGG_OP_STDDEV_POP) any_var = true;
            if (item.has_value_col) {
                if (agg.children.empty() || !agg.children[0] || agg.children[0]->IsVolatile() ||
                    agg.children[0]->HasSubquery() || ExprContainsErrorFunction(*agg.children[0])) return false;
                const LogicalType &vt = agg.children[0]->return_type;
                if ((item.agg_op == TENZZA_AGG_OP_MIN || item.agg_op == TENZZA_AGG_OP_MAX || item.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) && vt.id() == LogicalTypeId::INTERVAL) return false;
                if (item.agg_op == TENZZA_AGG_OP_AVG && agg.return_type.id() != LogicalTypeId::DOUBLE) return false;
                if (item.agg_op == TENZZA_AGG_OP_SUM_I128 && IsCheckedWideAggInputType(vt)) { item.agg_op = TENZZA_AGG_OP_SUM_CHECKED_I128; any_checked_i128 = true; }
                else if (item.agg_op == TENZZA_AGG_OP_AVG && IsCheckedWideAggInputType(vt)) { item.agg_op = TENZZA_AGG_OP_AVG_CHECKED_I128; any_checked_i128 = true; }
                if (vt.id() == LogicalTypeId::DECIMAL) {
                    const uint8_t ds = DecimalType::GetScale(vt);
                    if (ds > 0u) {
                        if (item.agg_op == TENZZA_AGG_OP_AVG || item.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) item.decimal_post_scale = ds;
                        else if (item.agg_op == TENZZA_AGG_OP_SUM_F64 || item.agg_op == TENZZA_AGG_OP_VAR_SAMP ||
                                 item.agg_op == TENZZA_AGG_OP_VAR_POP || item.agg_op == TENZZA_AGG_OP_STDDEV_SAMP ||
                                 item.agg_op == TENZZA_AGG_OP_STDDEV_POP) return false;
                    }
                }
            }
            items.push_back(std::move(item));
        }
    }

    PeeledProjFilterChain peeled;
    if (!PeelInterleavedProjFilterChain(node, items, synthetic_count, peeled)) return false;
    const std::vector<const ExecNode *> &proj_chain = peeled.proj_chain, &mid_filters = peeled.mid_filters;
    const ExecNode *mid_filter = mid_filters.empty() ? nullptr : mid_filters[0], *base_node = peeled.base_node;
    vector<unique_ptr<Expression>> &inlined_keys = peeled.inlined_keys, &inlined_aggs = peeled.inlined_aggs, &peeled_preds = peeled.peeled_preds;

    bool use_store_scan = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource store_src; std::vector<StoreColSpec> base_store_specs; vector<ColumnBinding> base_store_bindings;
    if (base_node->kind == ExecNodeKind::SEQ_SCAN && ResolveStoreScanSource(state, *base_node, store_src)) use_store_scan = true;
#endif
    std::vector<LogicalType> base_types; std::vector<size_t> generic_base_col_indices; vector<unique_ptr<Expression>> all_preds;

    if (use_store_scan) {
#ifdef TENZZA_PACKED_VARCHAR_130
        std::vector<StoreColSpec> scan_out_specs;
        if (!ResolveScanOutputSpecs(store_src, *base_node, scan_out_specs)) return false;
        std::unordered_map<uint32_t, idx_t> cidx_to_slot;
        auto get_or_add = [&](const StoreColSpec &sp, idx_t &slot_out) -> bool {
            if (sp.is_row_id) return false;
            auto it = cidx_to_slot.find(sp.cidx);
            if (it != cidx_to_slot.end() && base_store_specs[it->second].logical_type == sp.logical_type) { slot_out = it->second; return true; }
            slot_out = static_cast<idx_t>(base_store_specs.size()); base_store_specs.push_back(sp);
            base_store_bindings.push_back(ColumnBinding(std::numeric_limits<idx_t>::max(), slot_out)); base_types.push_back(sp.logical_type);
            if (it == cidx_to_slot.end()) cidx_to_slot[sp.cidx] = slot_out;
            return true;
        };
        if (base_node->table_filters && !base_node->table_filters->filters.empty()) {
            for (auto it = base_node->table_filters->filters.begin(); it != base_node->table_filters->filters.end(); ++it) {
                if (!it->second || IsTableFilterNoOpOptional(*it->second, 0)) continue;
                StoreColSpec sp; idx_t slot = 0;
                if (!IsTableFilterGpuExprSafe(*it->second, 0) || it->first >= base_node->column_ids.size() ||
                    !ResolveStoreColSpec(store_src, base_node->column_ids[it->first], sp) || !get_or_add(sp, slot)) return false;
                auto ref = make_uniq<BoundReferenceExpression>(sp.logical_type, slot); bool noop = false;
                unique_ptr<Expression> fe = TableFilterToGpuExpression(*it->second, *ref, 0, noop);
                if (noop) continue;
                if (!fe) return false;
                CheckNonBinaryCollationOrThrow(*fe); all_preds.push_back(std::move(fe));
            }
        }
        if (!base_node->expressions.empty()) {
            std::unordered_set<uint64_t> db; std::unordered_set<idx_t> ridxs; bool bad = false;
            for (size_t i = 0u; i < base_node->expressions.size(); ++i)
                if (!base_node->expressions[i] || !CollectExprRefsRecursive(*base_node->expressions[i], db, ridxs, bad) || bad || !db.empty()) return false;
            std::unordered_map<idx_t, idx_t> remap;
            for (auto it = ridxs.begin(); it != ridxs.end(); ++it) {
                StoreColSpec sp; idx_t slot = 0; bool ok = false;
                if (!base_node->table_function.projection_pushdown) ok = ResolveStoreColByPrimaryIdx(store_src, *it, sp);
                else {
                    const idx_t rel = base_node->projection_ids.empty() ? *it : ((*it < base_node->projection_ids.size()) ? base_node->projection_ids[*it] : base_node->column_ids.size());
                    ok = (rel < base_node->column_ids.size() && ResolveStoreColSpec(store_src, base_node->column_ids[rel], sp));
                }
                if (!ok || !get_or_add(sp, slot)) return false;
                remap[*it] = slot;
            }
            for (size_t i = 0u; i < base_node->expressions.size(); ++i) {
                unique_ptr<Expression> cp = base_node->expressions[i]->Copy();
                if (!RemapBoundRefsInPlace(*cp, remap)) return false;
                CheckNonBinaryCollationOrThrow(*cp); all_preds.push_back(std::move(cp));
            }
        }
        std::unordered_map<uint64_t, size_t> sbind;
        for (size_t i = 0u; i < base_node->output_bindings.size() && i < scan_out_specs.size(); ++i) sbind[ast_analysis::PackBindingKey(base_node->output_bindings[i])] = i;
        auto alloc_store = [&](size_t sidx, idx_t &so, LogicalType &to) -> bool {
            if (sidx >= scan_out_specs.size() || !get_or_add(scan_out_specs[sidx], so)) return false;
            to = scan_out_specs[sidx].logical_type; return true;
        };
        if (!ast_analysis::RewriteAllFusedExprsToCompactSlots(sbind, scan_out_specs.size(), alloc_store, peeled_preds, all_preds, inlined_keys, inlined_aggs)) return false;
        if (store_src.tz && !all_preds.empty()) PruneTautologicalTzdbPreds(*store_src.tz, base_store_specs, base_store_bindings, all_preds);
#endif
    } else {
        if (base_node->output_bindings.size() != base_node->output_types.size() || base_node->output_types.empty()) return false;
        std::unordered_map<size_t, idx_t> s2c;
        auto alloc_gen = [&](size_t sidx, idx_t &so, LogicalType &to) -> bool {
            if (sidx >= base_node->output_types.size()) return false;
            auto it = s2c.find(sidx);
            if (it != s2c.end()) so = it->second;
            else { so = static_cast<idx_t>(generic_base_col_indices.size()); generic_base_col_indices.push_back(sidx); base_types.push_back(base_node->output_types[sidx]); s2c[sidx] = so; }
            to = base_node->output_types[sidx]; return true;
        };
        std::unordered_map<uint64_t, size_t> bbind;
        for (size_t i = 0u; i < base_node->output_bindings.size(); ++i) bbind[ast_analysis::PackBindingKey(base_node->output_bindings[i])] = i;
        if (!ast_analysis::RewriteAllFusedExprsToCompactSlots(bbind, base_node->output_types.size(), alloc_gen, peeled_preds, all_preds, inlined_keys, inlined_aggs)) return false;
    }

    InlineE3SlotProgram filter_prog;
    bool deferred_non_e3_store_filter = false, deferred_non_e3_generic_filter = false;
    if (!all_preds.empty()) {
        bool safe = true;
        for (size_t i = 0u; i < all_preds.size() && safe; ++i) safe = all_preds[i] && ast_analysis::IsInlineE3ExprSafe(*all_preds[i], true);
        bool ok = false;
        if (safe) {
            ExprLoweringOptions fo; fo.site = ExprLoweringSite::WHERE_FILTER; fo.is_compressed_storage = use_store_scan; fo.external_input_types = base_types;
            ok = ast_analysis::ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerConjunction(all_preds, fo), base_types, LogicalType::BOOLEAN, true, filter_prog, true);
        }
        if (!ok) {
            if (!peeled.has_proj_below_filter && use_store_scan && mid_filters.size() <= 1u) { deferred_non_e3_store_filter = true; filter_prog = InlineE3SlotProgram(); }
            else if (!peeled.has_proj_below_filter && !proj_chain.empty() && mid_filters.size() == 1u && mid_filter) { deferred_non_e3_generic_filter = true; filter_prog = InlineE3SlotProgram(); }
            else return false;
        }
    }

    std::vector<InlineE3SlotProgram> key_progs(num_keys), deferred_compress_progs(num_keys);
    std::vector<idx_t> plain_key_slots(num_keys, 0); std::vector<uint8_t> key_is_plain(num_keys, 0u);
    bool any_inline_key = false, any_deferred_compress_key = false, all_keys_f2_fixed64 = (num_keys >= 1u && num_keys <= 8u);
    uint32_t total_f2_key_bits = 0u;
#ifdef TENZZA_PACKED_VARCHAR_130
    std::vector<uint32_t> store_slot_cidx;
    if (use_store_scan) {
        store_slot_cidx.reserve(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i)
            store_slot_cidx.push_back((base_store_specs[i].is_varchar || base_store_specs[i].is_row_id) ? std::numeric_limits<uint32_t>::max() : base_store_specs[i].cidx);
    }
#endif
    for (size_t k = 0u; k < num_keys; ++k) {
        const Expression &ke = *inlined_keys[k];
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &br = ke.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_key_slots[k] = br.index; key_is_plain[k] = 1u;
                TenzzaDType kdt = TENZZA_DTYPE_I64;
                if (!TryMapLogicalTypeToBridgeDType(br.return_type, kdt)) all_keys_f2_fixed64 = false;
                else if (ast_analysis::IsInlineE3Fixed64DType(kdt)) total_f2_key_bits += ast_analysis::InlineFixedKeyRawBits(kdt);
                else if (kdt == TENZZA_DTYPE_VARCHAR) {
                    bool e5_dict = false;
#ifdef TENZZA_PACKED_VARCHAR_130
                    if (use_store_scan && br.index < base_store_specs.size() && store_src.store) {
                        const int32_t lay = store_src.store->has_col(TenzzaColKey{store_src.table_hash, store_src.total_rows, base_store_specs[br.index].cidx, 0u});
                        e5_dict = (lay == TENZZA_COL_VARCHAR_DICT || (lay == TENZZA_COL_VARCHAR_NATIVE_COMP && GetStringExprEngineApi().HasTransientDictApi()));
                    }
#endif
                    if (!use_store_scan && br.index < generic_base_col_indices.size() &&
                        !ast_analysis::IsPipelineBreakerBaseNode(base_node)) {
                        const size_t sc = generic_base_col_indices[br.index];
                        e5_dict = ((sc < 64u && (base_node->opt_dict_output_mask & (1ULL << sc)) != 0ULL) ||
                                   base_node->kind == ExecNodeKind::SEQ_SCAN || base_node->kind == ExecNodeKind::PROJECTION || base_node->kind == ExecNodeKind::FILTER);
                    }
                    if (e5_dict) total_f2_key_bits += 32u; else all_keys_f2_fixed64 = false;
                } else all_keys_f2_fixed64 = false;
                continue;
            }
        }
#ifdef TENZZA_PACKED_VARCHAR_130
        if (use_store_scan &&
            ast_analysis::TryDeferBijectiveCompressIntKey(store_src.tz.get(), ke, node.output_types[k], base_types, store_slot_cidx,
                                                          plain_key_slots[k], deferred_compress_progs[k], all_keys_f2_fixed64, total_f2_key_bits)) {
            any_deferred_compress_key = true; continue;
        }
#endif
        if (!ast_analysis::IsInlineE3ExprSafe(ke)) return false;
        ExprLoweringOptions ko; ko.site = ExprLoweringSite::GROUP_BY_KEY; ko.is_compressed_storage = use_store_scan; ko.external_input_types = base_types;
        if (!ast_analysis::ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerExpression(ke, ko), base_types, node.output_types[k], false, key_progs[k])) return false;
        TenzzaDType ekdt = key_progs[k].out_dtype;
        if (!TryMapLogicalTypeToBridgeDType(node.output_types[k], ekdt) || ekdt != key_progs[k].out_dtype) return false;
        if (!ast_analysis::IsInlineE3Fixed64DType(ekdt)) all_keys_f2_fixed64 = false;
        else total_f2_key_bits += ast_analysis::InlineExprKeyTightBits(key_progs[k].program, ekdt);
        any_inline_key = true;
    }

    std::vector<InlineE3SlotProgram> agg_progs(eff_num_aggs);
    std::vector<idx_t> plain_agg_slots(eff_num_aggs, 0); std::vector<uint8_t> agg_vts(eff_num_aggs, static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY));
    bool any_inline_agg = false, any_vt_agg = false, any_v_plain_agg = false, any_inline_dist = false;
    const vector<ColumnBinding> empty_vbinds;
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        if (!items[a].has_value_col || !inlined_aggs[a]) continue;
        const Expression &ae = *inlined_aggs[a];
        if (ae.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const auto &br = ae.Cast<BoundReferenceExpression>();
            if (br.index < base_types.size() && base_types[br.index] == br.return_type) {
                plain_agg_slots[a] = br.index; TenzzaDType adt = TENZZA_DTYPE_I64;
                if (TryMapLogicalTypeToBridgeDType(br.return_type, adt) && adt == TENZZA_DTYPE_VARCHAR) any_v_plain_agg = true;
                continue;
            }
        }
        uint32_t vslot = 0u; uint8_t vvt = static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY);
        if (state.forced_variant.compare(0, 4, "str.") != 0 && IsAggOpEligibleForVarcharLenTransform(items[a].agg_op) &&
            ExtractVarcharLenAggInput(ae, empty_vbinds, base_types, vslot, vvt)) {
            plain_agg_slots[a] = static_cast<idx_t>(vslot);
            if (items[a].agg_op != TENZZA_AGG_OP_COUNT) { agg_vts[a] = vvt; if (items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX) items[a].kernel_out_dtype = TENZZA_DTYPE_I64; }
            any_vt_agg = true; continue;
        }
        if (!ast_analysis::IsInlineE3ExprSafe(ae, true)) return false;
        ExprLoweringOptions ao; ao.site = ExprLoweringSite::AGG_INPUT; ao.is_compressed_storage = use_store_scan; ao.external_input_types = base_types;
        if (!ast_analysis::ValidateLoweredInlineE3Program(ExprProgramLowerer::LowerExpression(ae, ao), base_types, ae.return_type, false, agg_progs[a], true)) return false;
        if (items[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) any_inline_dist = true;
        any_inline_agg = true;
    }

    const bool has_limit = (override_opts && override_opts->has_limit);
#ifdef TENZZA_PACKED_VARCHAR_130
    if (use_store_scan && store_src.tz && num_keys == 0u && !synthetic_count && !any_distinct && !any_var && !any_inline_agg && !any_vt_agg &&
        (state.forced_variant.empty() || state.forced_variant == "agg.a0_tree_rle") && (!has_limit || (override_opts->limit_k > 0ULL && override_opts->offset_m == 0ULL))) {
        TzdbRgTriStateResult mts;
        if (all_preds.empty() || (ClassifyTzdbRgsTriStateStoreExprs(*store_src.tz, base_store_specs, base_store_bindings, all_preds, mts) && mts.all_surviving_match())) {
            for (size_t i = 0u; i < all_preds.size(); ++i) if (all_preds[i]) CheckNonBinaryCollationOrThrow(*all_preds[i]);
            std::vector<TzdbMetaAggReq> mreqs(eff_num_aggs);
            for (size_t a = 0u; a < eff_num_aggs; ++a) { mreqs[a].agg_op = static_cast<int32_t>(items[a].agg_op); mreqs[a].return_type = items[a].return_type; mreqs[a].decimal_post_scale = items[a].decimal_post_scale; if (items[a].has_value_col && plain_agg_slots[a] < base_store_specs.size()) { mreqs[a].cidx = base_store_specs[plain_agg_slots[a]].cidx; mreqs[a].input_type = base_store_specs[plain_agg_slots[a]].logical_type; } }
            shared_ptr<ColumnDataCollection> one_row;
            if (BuildTzdbMetadataOneRowCollection(state.exec_ctx.client, *store_src.tz, all_preds.empty() ? nullptr : &mts.all_match_rgs, mreqs, node.output_types, one_row)) {
                AddStorageRgPruned(static_cast<int64_t>(store_src.tz->rg_count())); SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(store_src.tz->transport_kind()));
                state.RecordVariant("agg.a0_tree_rle", "ungrouped_fixed_aggregate"); if (captured_work_out) captured_work_out->valid = false; out_table = MakeHostBackedTable(state, one_row, node.output_bindings); return true;
            }
        }
    }
#endif
    const bool breaker_base = ast_analysis::IsPipelineBreakerBaseNode(base_node);
    size_t pre_sip_idx = 0u; uint32_t pre_sip_col = 0u;
    const bool has_sip_cand = !has_limit && !breaker_base && num_keys > 0u &&
        FindMatchingActiveSipBloom(state, node, base_node, use_store_scan, generic_base_col_indices,
                                   key_is_plain, plain_key_slots, base_types, nullptr, nullptr, pre_sip_idx, pre_sip_col);
    bool ungrouped_store_e5 = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    ungrouped_store_e5 = (num_keys == 0u) && use_store_scan && !deferred_non_e3_store_filter && !any_distinct && !any_var && !any_v_plain_agg &&
                         eff_num_aggs <= 16u && store_src.total_rows >= 250000ULL && (state.forced_variant.empty() || state.forced_variant == "agg.a0_tree_rle");
#endif
    std::vector<TenzzaBitmaskDistinctHint> bm_hints;
    const bool can_bm_dist = any_distinct && !has_limit && !filter_prog.active && !any_inline_key && !any_inline_agg && !any_vt_agg && !any_v_plain_agg && !any_checked_i128 && num_keys <= 2u && state.forced_variant.empty() && BuildTzdbVerifiedBitmaskDistinctHints(state.exec_ctx.client, node, bm_hints);
    const bool pref_e5 = (((!breaker_base && node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT) || ungrouped_store_e5) && !any_distinct && !any_var && !any_v_plain_agg);
    if (!can_bm_dist && !filter_prog.active && !any_inline_key && !any_inline_agg && !any_deferred_compress_key && !any_vt_agg && !any_checked_i128 && !has_sip_cand && !pref_e5) return false;
    if (any_distinct && !can_bm_dist && !has_limit && !filter_prog.active && !any_inline_key && state.forced_variant.empty()) return false;

    const bool can_f1 = (num_keys == 0u) && !any_distinct && !any_v_plain_agg && (filter_prog.active || any_inline_agg || any_vt_agg || any_checked_i128 || pref_e5);
    const bool can_f2_shape = (num_keys >= 1u && num_keys <= 8u) && all_keys_f2_fixed64 && (num_keys <= 2u || total_f2_key_bits <= 128u) &&
                              eff_num_aggs <= TENZZA_AGG_MAX_AGGS && !any_var && !any_v_plain_agg && !any_inline_dist;
    const bool can_f2_direct = can_f2_shape && !has_limit && (filter_prog.active || any_inline_key || any_inline_agg || any_vt_agg || any_checked_i128 || has_sip_cand || pref_e5);
    const bool can_a7_bm = ((num_keys > 0u) && (filter_prog.active || any_deferred_compress_key) && !any_inline_key && !any_inline_agg) || ((num_keys == 0u) && filter_prog.active && !any_inline_agg);
    const bool can_vt_dir = any_vt_agg && !any_inline_key && !any_inline_agg;

    uint64_t pre_ndv = override_opts ? override_opts->estimated_ndv : 0ULL, pre_rows = 0ULL;
#ifdef TENZZA_PACKED_VARCHAR_130
    if (use_store_scan) pre_rows = store_src.total_rows;
#endif
    if (pre_ndv == 0ULL && num_keys > 0u) {
        if (node.est_stats.populated && node.est_stats.from_runtime_aqe && node.est_stats.exact_row_upper_bound > 0ULL) {
            pre_ndv = node.est_stats.exact_row_upper_bound;
        } else if (pre_rows > 0ULL) {
            pre_ndv = EstimateGroupedAggNdv(state, node, pre_rows);
        }
    }

    bool only_comp_keys = any_inline_key && !filter_prog.active && !any_inline_agg;
    for (size_t k = 0u; only_comp_keys && k < num_keys; ++k) {
        if (!key_progs[k].active) continue;
        const Expression *ke = inlined_keys[k].get();
        while (ke && ke->GetExpressionClass() == ExpressionClass::BOUND_CAST) ke = ke->Cast<BoundCastExpression>().child.get();
        if (!ke || ke->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
            !StringUtil::StartsWith(CanonicalFuncName(ke->Cast<BoundFunctionExpression>()), "__internal_compress_integral_")) only_comp_keys = false;
    }
    if (only_comp_keys && state.forced_variant != "agg.a4_global_hash" &&
        ((!has_limit && num_keys == 1u && pre_ndv > 0ULL && pre_ndv <= 32ULL) || (has_limit && override_opts && override_opts->order_by_agg_idx != std::numeric_limits<uint32_t>::max()))) return false;

    const bool can_f2_topk = can_f2_shape && has_limit && state.forced_variant != "agg.a7_bloom_topk" &&
                             (!override_opts || (override_opts->sec_tiebreak_flags & 0x01u) == 0u) &&
                             ((use_store_scan && pre_rows <= 2097152ULL) || (pre_ndv > 0ULL && pre_ndv <= 524288ULL)) &&
                             (filter_prog.active || any_inline_key || any_inline_agg || any_checked_i128 || pref_e5);
    if (!can_f1 && !can_f2_direct && !can_a7_bm && !can_vt_dir && !can_f2_topk && !can_bm_dist) return false;

    auto emit_empty = [&]() -> bool {
        RecordEmptyGroupedAggVariant(state, override_opts);
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        if (captured_work_out) captured_work_out->valid = false;
        return true;
    };

    DeviceTable fb_base; const ExecNode *fb_base_node = nullptr;
    std::unique_ptr<ScopedStoreRefPinGuard> fb_pin;
    auto fail_with_fallback = [&]() -> bool {
        if (fallback_child_table_out != nullptr && fb_base_node != nullptr) {
            if (fb_base_node == node.children[0].get()) {
                fb_base.device_id = state.device_id;
                *fallback_child_table_out = std::move(fb_base);
            } else {
                std::vector<const ExecNode *> ops_td;
                const ExecNode *cur = node.children[0].get();
                while (cur != nullptr && cur != fb_base_node && ops_td.size() < 32u) {
                    if ((cur->kind != ExecNodeKind::FILTER && cur->kind != ExecNodeKind::PROJECTION) ||
                        cur->children.size() != 1u || !cur->children[0]) { cur = nullptr; break; }
                    ops_td.push_back(cur); cur = cur->children[0].get();
                }
                if (cur == fb_base_node) {
                    std::vector<const ExecNode *> ops_bu(ops_td.rbegin(), ops_td.rend());
                    DeviceTable rep = scan_source_detail::ApplyLinearUnaryOpsOnMorsel(state, ops_bu, std::move(fb_base), true);
                    if (rep.row_count == 0ULL) rep = MakeEmptyTableFromSchema(node.children[0]->output_types, node.children[0]->output_bindings, state.device_id);
                    rep.device_id = state.device_id;
                    *fallback_child_table_out = std::move(rep);
                }
            }
            fb_base_node = nullptr;
        }
        return false;
    };

    DeviceTable base_table;
    if (use_store_scan && !deferred_non_e3_store_filter) {
#ifdef TENZZA_PACKED_VARCHAR_130
        RowGroupPruneResult zm_pr; bool have_zm = false, zm_empty_ungrouped = false, ts_all_match_skip = false; TzdbRgTriStateResult ts_e3;
        if (store_src.tz && !all_preds.empty()) {
            if (ClassifyTzdbRgsTriStateStoreExprs(*store_src.tz, base_store_specs, base_store_bindings, all_preds, ts_e3) && ts_e3.all_surviving_match()) {
                for (size_t i = 0u; i < all_preds.size(); ++i) if (all_preds[i]) CheckNonBinaryCollationOrThrow(*all_preds[i]);
                if (ts_e3.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(ts_e3.pruned_rgs));
                if (ts_e3.all_pruned()) { SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(store_src.tz->transport_kind())); if (num_keys > 0u) return emit_empty(); zm_empty_ungrouped = true; base_table.device_id = state.device_id; base_table.columns.resize(base_store_specs.size()); for (size_t i = 0u; i < base_store_specs.size(); ++i) { base_table.columns[i].logical_type = base_store_specs[i].logical_type; base_table.columns[i].dtype = base_store_specs[i].dtype; base_table.columns[i].device_id = state.device_id; } }
                else { filter_prog.active = false; ts_all_match_skip = (ts_e3.pruned_rgs > 0u); }
            } else if (PruneTzdbRowGroupsFromGpuPreds(*store_src.tz, base_store_specs, base_store_bindings, all_preds, zm_pr)) {
                have_zm = true;
                if (zm_pr.surviving.empty()) { for (size_t i = 0u; i < all_preds.size(); ++i) if (all_preds[i] && ops_detail::PredMayThrowAtRuntime(*all_preds[i])) return false; if (zm_pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs)); SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(store_src.tz->transport_kind())); if (num_keys > 0u) return emit_empty(); zm_empty_ungrouped = true; base_table.device_id = state.device_id; base_table.columns.resize(base_store_specs.size()); for (size_t i = 0u; i < base_store_specs.size(); ++i) { base_table.columns[i].logical_type = base_store_specs[i].logical_type; base_table.columns[i].dtype = base_store_specs[i].dtype; base_table.columns[i].device_id = state.device_id; } }
                else if (zm_pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
                if (!zm_empty_ungrouped && zm_pr.pruned_rgs > 0u && zm_pr.surviving_rows * 10ULL < store_src.total_rows) return false;
            }
        }
        if (!zm_empty_ungrouped) {
        std::vector<uint8_t> active_slot(base_store_specs.size(), 0u);
        MarkActiveBaseSlots(&filter_prog, key_progs, plain_key_slots, items, agg_progs, plain_agg_slots, active_slot);
        std::vector<StoreColSpec> needed_specs;
        for (size_t i = 0u; i < base_store_specs.size(); ++i) if (active_slot[i] != 0u) needed_specs.push_back(base_store_specs[i]);
        if (filter_prog.active) {
            std::unordered_set<idx_t> fslots(filter_prog.input_base_slots.begin(), filter_prog.input_base_slots.end());
            const uint64_t budget = EstimateCoordinatedStoreBudgetBytes(), cur_res = GetStoreResidentBytesSafe(store_src);
            uint64_t cold_b = 0ULL; bool cold_sec = false;
            for (size_t i = 0u; i < base_store_specs.size(); ++i) {
                if (active_slot[i] == 0u) continue;
                const StoreColSpec &sp = base_store_specs[i]; TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                if (MapStoreLayoutToStorageKind(store_src.store->has_col(TenzzaColKey{store_src.table_hash, store_src.total_rows, sp.cidx, 0u}), sp.is_varchar, sk)) continue;
                if (sp.is_varchar) return false;
                if (!fslots.count(static_cast<idx_t>(i))) cold_sec = true;
                if (store_src.tz) { const uint64_t eb = EstimateTzdbFullColGpuBytes(*store_src.tz, sp); cold_b = (eb <= std::numeric_limits<uint64_t>::max() - cold_b) ? (cold_b + eb) : std::numeric_limits<uint64_t>::max(); }
            }
            if (cold_sec && store_src.tz && (IsVramTightForColdCol(cur_res, cold_b, budget) || (budget > 0ULL && cur_res >= (budget * 3ULL) / 4ULL))) return false;
        }
        std::unordered_map<uint32_t, DeviceColumn> rrefs;
        if (!EnsureStoreBaseColumnRefs(state, store_src, needed_specs, rrefs)) return false;
        base_table.row_count = store_src.total_rows; base_table.device_id = state.device_id; base_table.columns.resize(base_store_specs.size());
        for (size_t i = 0u; i < base_store_specs.size(); ++i) {
            if (active_slot[i] == 0u) { base_table.columns[i].logical_type = base_store_specs[i].logical_type; base_table.columns[i].dtype = base_store_specs[i].dtype; base_table.columns[i].row_count = store_src.total_rows; base_table.columns[i].device_id = state.device_id; continue; }
            auto rit = rrefs.find(base_store_specs[i].cidx); if (rit == rrefs.end()) return false;
            DeviceColumn col = ShareColumn(rit->second); col.logical_type = base_store_specs[i].logical_type; base_table.columns[i] = std::move(col);
        }
        if (ts_all_match_skip) { uint64_t tsurv = 0ULL; if (!BuildTzdbMergedTriStateBitmaskOnGpu(*store_src.tz, ts_e3, nullptr, 0ULL, state.device_id, base_table.filter_bitmask, tsurv)) return false; base_table.has_filter_bitmask = true; base_table.has_filter_surviving_count = true; base_table.filter_surviving_count = tsurv; }
        else if (have_zm && zm_pr.pruned_rgs > 0u && store_src.total_rows > 0ULL && zm_pr.surviving_rows * 4ULL < store_src.total_rows * 3ULL)
            BuildZoneMapBitmaskOnTable(store_src, zm_pr, state.device_id, base_table);
        }
#endif
    } else if ((use_store_scan && deferred_non_e3_store_filter) || (deferred_non_e3_generic_filter && mid_filter)) {
#ifdef TENZZA_PACKED_VARCHAR_130
        const size_t nslots = use_store_scan ? base_store_specs.size() : generic_base_col_indices.size();
#else
        const size_t nslots = generic_base_col_indices.size();
#endif
        std::vector<uint8_t> needed(nslots, 0u);
        MarkActiveBaseSlots(nullptr, key_progs, plain_key_slots, items, agg_progs, plain_agg_slots, needed);
        std::vector<int64_t> s2f(nslots, -1LL); const ExecNode *froot = mid_filter ? mid_filter : base_node;
        if (use_store_scan) {
#ifdef TENZZA_PACKED_VARCHAR_130
            std::vector<StoreColSpec> sos; if (!ResolveScanOutputSpecs(store_src, *base_node, sos)) return false;
            std::unordered_map<uint32_t, size_t> c2f;
            const size_t nf = (mid_filter && !mid_filter->projection_map.empty()) ? mid_filter->projection_map.size() : sos.size();
            for (size_t i = 0u; i < nf; ++i) {
                const size_t si = (mid_filter && !mid_filter->projection_map.empty()) ? static_cast<size_t>(mid_filter->projection_map[i]) : i;
                if (si < sos.size() && !sos[si].is_row_id && !c2f.count(sos[si].cidx)) c2f[sos[si].cidx] = i;
            }
            for (size_t i = 0u; i < nslots; ++i) { if (needed[i] == 0u) continue; auto it = c2f.find(base_store_specs[i].cidx); if (it == c2f.end()) return false; s2f[i] = static_cast<int64_t>(it->second); }
#endif
        } else {
            std::unordered_map<size_t, size_t> b2f;
            if (!mid_filter->projection_map.empty()) for (size_t fi = 0u; fi < mid_filter->projection_map.size(); ++fi) { const size_t bi = static_cast<size_t>(mid_filter->projection_map[fi]); if (!b2f.count(bi)) b2f[bi] = fi; }
            else for (size_t bi = 0u; bi < base_node->output_types.size(); ++bi) b2f[bi] = bi;
            for (size_t i = 0u; i < nslots; ++i) { if (needed[i] == 0u) continue; auto it = b2f.find(generic_base_col_indices[i]); if (it == b2f.end()) return false; s2f[i] = static_cast<int64_t>(it->second); }
        }
        DeviceTable ctbl; { ScopedActivePlanGuard g(state, nullptr); ctbl = ExecuteExecNode(state, *froot); }
        EnsureHostTableUploadedToGpu(state, ctbl); if (num_keys > 0u && ctbl.row_count == 0ULL) return emit_empty();
        if (fallback_child_table_out != nullptr) { fb_base = ShareTable(ctbl); fb_base_node = froot; fb_pin.reset(new ScopedStoreRefPinGuard(fb_base, nullptr)); }
        base_table.row_count = ctbl.row_count; base_table.device_id = state.device_id; ShareFilterBitmaskMeta(ctbl, base_table); base_table.columns.resize(nslots);
        for (size_t i = 0u; i < nslots; ++i) { if (s2f[i] < 0LL) continue; if (static_cast<size_t>(s2f[i]) >= ctbl.columns.size()) return fail_with_fallback(); base_table.columns[i] = ShareColumn(ctbl.columns[static_cast<size_t>(s2f[i])]); }
    } else {
        DeviceTable ctbl; { ScopedActivePlanGuard g(state, nullptr); ctbl = ExecuteExecNode(state, *base_node); }
        EnsureHostTableUploadedToGpu(state, ctbl); if (num_keys > 0u && ctbl.row_count == 0ULL) return emit_empty();
        if (fallback_child_table_out != nullptr) { fb_base = ShareTable(ctbl); fb_base_node = base_node; fb_pin.reset(new ScopedStoreRefPinGuard(fb_base, nullptr)); }
        base_table.row_count = ctbl.row_count; base_table.device_id = state.device_id; ShareFilterBitmaskMeta(ctbl, base_table);
        base_table.columns.reserve(generic_base_col_indices.size());
        for (size_t i = 0u; i < generic_base_col_indices.size(); ++i) { if (generic_base_col_indices[i] >= ctbl.columns.size()) return fail_with_fallback(); base_table.columns.push_back(ShareColumn(ctbl.columns[generic_base_col_indices[i]])); }
    }

    auto bind_views = [&](InlineE3SlotProgram &sp) -> bool {
        if (!sp.active) return true;
        agg_sink_detail::ApplyAggExprSpecPolicyFlag(state, &node.phys_plan, sp.program);
        sp.input_views.clear(); sp.input_views.reserve(sp.input_base_slots.size());
        for (size_t i = 0u; i < sp.input_base_slots.size(); ++i) {
            const idx_t slot = sp.input_base_slots[i]; if (slot >= base_table.columns.size()) return false;
            const DeviceColumn &col = base_table.columns[slot];
            if (col.IsIndexedStoreRef() || (col.storage_kind != TENZZA_STORAGE_FLAT && col.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) || col.dtype != sp.input_expected_dtypes[i]) return false;
            sp.input_views.push_back(col.MakeView());
        }
        return true;
    };
    const bool zero_ungrouped = (num_keys == 0u && base_table.row_count == 0ULL);
    if (zero_ungrouped) filter_prog.active = false;
    if (!bind_views(filter_prog)) return fail_with_fallback();
    for (size_t k = 0u; k < num_keys; ++k) if (!bind_views(key_progs[k])) return fail_with_fallback();
    for (size_t a = 0u; !zero_ungrouped && a < eff_num_aggs; ++a) if (!bind_views(agg_progs[a])) return fail_with_fallback();

    if (use_store_scan && !deferred_non_e3_store_filter && num_keys > 0u) {
        std::vector<idx_t> vns; std::unordered_set<idx_t> seen;
        for (size_t k = 0u; k < num_keys; ++k) {
            if (key_progs[k].active) continue;
            const idx_t s = plain_key_slots[k];
            if (s < base_table.columns.size() && base_table.columns[s].storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF && seen.insert(s).second) vns.push_back(s);
        }
        if (!vns.empty()) {
            const uint64_t nb = agg_sink_detail::SaturatingMulU64(static_cast<uint64_t>(vns.size()), agg_sink_detail::SaturatingMulU64(base_table.row_count, 4ULL));
            const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
            if (base_table.row_count < 500000ULL || !(any_inline_agg || any_checked_i128) ||
                (agg_sink_detail::IsHeadroomKnown(hr) && hr < agg_sink_detail::SaturatingAddU64(nb, 512ULL << 20))) return false;
            for (size_t i = 0u; i < vns.size(); ++i) { DeviceColumn td; if (!LiftVNativeToCanonicalTransientDictOnGpu(state, base_table.columns[vns[i]], 262144u, td)) return false; base_table.columns[vns[i]] = std::move(td); }
        }
    }

    DeviceTable work_table; work_table.row_count = base_table.row_count; work_table.device_id = state.device_id;
    ShareFilterBitmaskMeta(base_table, work_table); std::unordered_map<idx_t, uint32_t> b2w;
    auto ensure_wcol = [&](idx_t bs) -> uint32_t {
        auto it = b2w.find(bs); if (it != b2w.end()) return it->second;
        const uint32_t wi = static_cast<uint32_t>(work_table.columns.size()); work_table.columns.push_back(ShareColumn(base_table.columns[bs])); b2w[bs] = wi; return wi;
    };

    std::vector<TenzzaAggKeySpec> key_specs(num_keys); std::vector<const TenzzaExprProgramDesc *> kp_ptrs(num_keys, nullptr);
    std::vector<const TenzzaColumnView *> kp_cols(num_keys, nullptr); std::vector<uint32_t> kp_ncols(num_keys, 0u);
    std::vector<LogicalType> fk_types(num_keys, LogicalType::BIGINT); std::vector<TenzzaDType> fk_dtypes(num_keys, TENZZA_DTYPE_I64);
    for (size_t k = 0u; k < num_keys; ++k) {
        std::memset(&key_specs[k], 0, sizeof(TenzzaAggKeySpec));
        if (key_progs[k].active) {
            kp_ptrs[k] = &key_progs[k].program; kp_cols[k] = key_progs[k].input_views.empty() ? nullptr : &key_progs[k].input_views[0];
            kp_ncols[k] = static_cast<uint32_t>(key_progs[k].input_views.size()); fk_types[k] = key_progs[k].out_logical_type; fk_dtypes[k] = key_progs[k].out_dtype;
        } else { key_specs[k].col_idx = ensure_wcol(plain_key_slots[k]); fk_types[k] = base_table.columns[plain_key_slots[k]].logical_type; fk_dtypes[k] = base_table.columns[plain_key_slots[k]].dtype; }
    }

    std::vector<TenzzaAggSpec> agg_specs(eff_num_aggs); std::vector<const TenzzaExprProgramDesc *> ap_ptrs(eff_num_aggs, nullptr);
    std::vector<const TenzzaColumnView *> ap_cols(eff_num_aggs, nullptr); std::vector<uint32_t> ap_ncols(eff_num_aggs, 0u);
    std::vector<LogicalType> out_agg_types; std::vector<TenzzaDType> out_agg_dtypes; std::vector<uint64_t> out_agg_vcaps;
    for (size_t a = 0u; a < eff_num_aggs; ++a) {
        std::memset(&agg_specs[a], 0, sizeof(TenzzaAggSpec));
        int32_t eff_op = static_cast<int32_t>(items[a].agg_op);
        if (zero_ungrouped && (eff_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || eff_op == TENZZA_AGG_OP_AVG_CHECKED_I128))
            eff_op = (eff_op == TENZZA_AGG_OP_SUM_CHECKED_I128) ? TENZZA_AGG_OP_SUM_I128 : TENZZA_AGG_OP_AVG;
        agg_specs[a].agg_op = eff_op; agg_specs[a].distinct_tier_hint = TENZZA_AGG_DISTINCT_AUTO; agg_specs[a].val_transform = agg_vts[a];
        if (items[a].has_value_col) {
            if (agg_progs[a].active && !zero_ungrouped) { ap_ptrs[a] = &agg_progs[a].program; ap_cols[a] = agg_progs[a].input_views.empty() ? nullptr : &agg_progs[a].input_views[0]; ap_ncols[a] = static_cast<uint32_t>(agg_progs[a].input_views.size()); }
            else if (agg_progs[a].active) {
                DeviceColumn zc; zc.logical_type = agg_progs[a].out_logical_type; zc.dtype = agg_progs[a].out_dtype; zc.device_id = state.device_id;
                agg_specs[a].value_col_idx = static_cast<uint32_t>(work_table.columns.size()); work_table.columns.push_back(std::move(zc));
            } else {
                const uint32_t wi = ensure_wcol(plain_agg_slots[a]); agg_specs[a].value_col_idx = wi; const DeviceColumn &vc = work_table.columns[wi];
                if ((items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX) && agg_vts[a] == static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY) && vc.dtype == TENZZA_DTYPE_VARCHAR)
                    items[a].varchar_out_cap = vc.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vc.byte_count);
            }
        }
        const bool mm_vt = (agg_vts[a] != static_cast<uint8_t>(TENZZA_AGG_VAL_IDENTITY)) && (items[a].agg_op == TENZZA_AGG_OP_MIN || items[a].agg_op == TENZZA_AGG_OP_MAX);
        out_agg_types.push_back(mm_vt ? LogicalType::BIGINT : items[a].return_type); out_agg_dtypes.push_back(items[a].kernel_out_dtype); out_agg_vcaps.push_back(items[a].varchar_out_cap);
    }
    if (work_table.columns.empty())
        for (size_t i = 0u; i < base_table.columns.size(); ++i)
            if (base_table.columns[i].row_count == base_table.row_count && (base_table.columns[i].IsStoreRef() || base_table.columns[i].data.Data() != nullptr || base_table.row_count == 0ULL)) { work_table.columns.push_back(ShareColumn(base_table.columns[i])); break; }

    TenzzaAggFusedExprInput fi; std::memset(&fi, 0, sizeof(fi));
    if (filter_prog.active) { fi.filter_prog_or_null = &filter_prog.program; fi.filter_cols_or_null = filter_prog.input_views.empty() ? nullptr : &filter_prog.input_views[0]; fi.num_filter_cols = static_cast<uint32_t>(filter_prog.input_views.size()); }
    if (any_inline_key && !kp_ptrs.empty()) { fi.key_progs_or_null = &kp_ptrs[0]; fi.key_prog_cols_or_null = &kp_cols[0]; fi.key_prog_num_cols_or_null = &kp_ncols[0]; }
    if (any_inline_agg && !ap_ptrs.empty()) { fi.agg_progs_or_null = &ap_ptrs[0]; fi.agg_prog_cols_or_null = &ap_cols[0]; fi.agg_prog_num_cols_or_null = &ap_ncols[0]; }

    GroupedAggExecOptions eff_opts; if (override_opts) eff_opts = *override_opts;
    const uint64_t obs_rows = (base_table.has_filter_bitmask && base_table.has_filter_surviving_count && base_table.filter_surviving_count <= base_table.row_count) ? base_table.filter_surviving_count : base_table.row_count;
    if (eff_opts.estimated_ndv == 0ULL && num_keys > 0u) {
        if (node.est_stats.populated && node.est_stats.from_runtime_aqe && node.est_stats.exact_row_upper_bound > 0ULL) {
            eff_opts.estimated_ndv = node.est_stats.exact_row_upper_bound;
        } else if (ast_analysis::IsPipelineBreakerBaseNode(base_node) && obs_rows >= 262144ULL) {
            std::vector<const Expression *> kes(num_keys, nullptr); for (size_t k = 0u; k < num_keys; ++k) kes[k] = node.groups[k].get();
            eff_opts.estimated_ndv = EstimateKeyExprsNdv(state, (!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr, kes, obs_rows, 0ULL);
        } else eff_opts.estimated_ndv = EstimateGroupedAggNdv(state, node, obs_rows);
    }
    if (eff_opts.estimated_ndv > obs_rows) eff_opts.estimated_ndv = obs_rows;

    const bool use_f2_topk = can_f2_topk && (base_table.row_count <= 2097152ULL || (eff_opts.estimated_ndv > 0ULL && eff_opts.estimated_ndv <= 524288ULL));
    if (has_limit && !use_f2_topk && !can_a7_bm && !can_vt_dir) return fail_with_fallback();
    GroupedAggExecOptions dopts = eff_opts; if (use_f2_topk) agg_sink_detail::ClearAggLimitOptions(dopts);

    const bool has_fprog = !zero_ungrouped && (filter_prog.active || any_inline_key || any_inline_agg);
    E5FusedSipDispatchOptions e5_opts; size_t msip_idx = 0u; uint32_t msip_wcol = 0u;
    const bool matched_sip = !has_limit && num_keys > 0u &&
        FindMatchingActiveSipBloom(state, node, base_node, use_store_scan, generic_base_col_indices, key_is_plain, plain_key_slots, base_types, &key_specs, &work_table, msip_idx, msip_wcol);
    if (matched_sip) {
        e5_opts.sip_bloom_or_null = state.active_sip_blooms[msip_idx].bloom; e5_opts.sip_key_col_idx = msip_wcol;
        e5_opts.sip_only_entry = !filter_prog.active && !any_inline_key && !any_inline_agg && !any_deferred_compress_key && !any_vt_agg && !any_checked_i128 && !pref_e5;
    }
    e5_opts.prefer_e5_fused_api = !zero_ungrouped && (has_fprog || any_checked_i128 || pref_e5 || matched_sip);

    std::vector<DeviceColumn> okc, oac; TenzzaAggResultDesc rdesc; std::memset(&rdesc, 0, sizeof(rdesc));
    const bool has_filt = filter_prog.active || base_table.has_filter_bitmask;
    bool sip_applied = false, agg_unsup = false, ran_ok = false;
    try {
        if (can_bm_dist && !zero_ungrouped) ran_ok = ExecuteVerifiedBitmaskDistinctAgg(state, work_table, key_specs, agg_specs, fk_types, out_agg_types, out_agg_dtypes, bm_hints, eff_opts.estimated_ndv, okc, oac, rdesc);
        else ran_ok = RunFusedE5AggWithRetry(state, work_table, key_specs, agg_specs, out_agg_types, out_agg_dtypes, out_agg_vcaps, variant_hint, &dopts,
                                        has_fprog ? &fi : nullptr, has_fprog ? &fk_types : nullptr, has_fprog ? &fk_dtypes : nullptr, e5_opts, okc, oac, rdesc, &sip_applied, &agg_unsup);
    } catch (const OutOfRangeException &) {
        DiagnoseFusedConversions(state, base_table, filter_prog, key_progs, agg_progs);
        if (num_keys > 0u && has_filt && (any_inline_key || any_inline_agg)) return fail_with_fallback();
        throw;
    }
    if (!ran_ok || agg_unsup) return fail_with_fallback();
    if (matched_sip && sip_applied) state.active_sip_blooms[msip_idx].applied = true;

    DeviceTable out; out.row_count = rdesc.out_num_groups; out.device_id = state.device_id; out.bindings = node.output_bindings; out.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < okc.size(); ++k) out.columns.push_back(std::move(okc[k]));
    if (!synthetic_count) {
        for (size_t a = 0u; a < oac.size(); ++a) {
            DeviceColumn col = std::move(oac[a]);
            if (items[a].decimal_post_scale > 0u) col = ScaleDecimalF64OnGpu(state, col, items[a].decimal_post_scale);
            out.columns.push_back(agg_sink_detail::CastAggColToReturnType(state, std::move(col), items[a].return_type));
        }
    }
    if (use_f2_topk) { out = ApplyDeferredDictTopKOnGpu(state, std::move(out), node, eff_opts, num_keys, num_aggs); out.bindings = node.output_bindings; }
    if (any_deferred_compress_key) {
        for (size_t k = 0u; k < num_keys && k < out.columns.size(); ++k) {
            if (!deferred_compress_progs[k].active) continue;
            if (out.row_count == 0ULL) out.columns[k] = AllocateDeviceColumn(node.output_types[k], deferred_compress_progs[k].out_dtype, 0ULL, 0ULL, true, state.device_id);
            else {
                agg_sink_detail::ApplyAggExprSpecPolicyFlag(state, &node.phys_plan, deferred_compress_progs[k].program);
                std::vector<const DeviceColumn *> sin(1u, &out.columns[k]);
                out.columns[k] = RunCompiledProgramOnGpu(state, deferred_compress_progs[k].program, sin, node.output_types[k]);
            }
        }
    }
    if (captured_work_out) captured_work_out->valid = false;
    out_table = std::move(out); return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
