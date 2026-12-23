// SPDX-License-Identifier: Apache-2.0
// E5 whole-stage JIT SIP Bloom pushdown, checked-I128 routing, interleaved
// (PROJECTION | FILTER)* peeling, and zero-copy TransientDict key output helpers.
// Strict -std=c++11.

#include "executor/ops_agg_e5_sip_helper.hpp"

#include "planner/column_type.hpp"
#include "planner/gpu_cost_model.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/explain_analyze.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

// Defined in ops_common.cpp.
uint64_t ComputeSafeHighCardGroupCap(int32_t device_id, uint64_t eff_input_rows,
                                     uint64_t estimated_ndv, bool has_limit, uint32_t num_keys,
                                     uint32_t num_aggs, bool all_fixed_keys_and_aggs,
                                     uint64_t bytes_per_group, uint64_t default_cap,
                                     uint64_t initial_floor);

namespace {

bool IsTrivialProjForPeel(const ExecNode &pn) {
    if (pn.kind != ExecNodeKind::PROJECTION) {
        return false;
    }
    for (size_t i = 0u; i < pn.expressions.size(); ++i) {
        if (!pn.expressions[i]) {
            return false;
        }
        const ExpressionClass cls = pn.expressions[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF) {
            return false;
        }
    }
    return true;
}

bool SubstituteSingleProjLayerLocal(unique_ptr<Expression> &expr_ptr,
                                    const ExecNode &proj_node,
                                    const std::unordered_map<uint64_t, size_t> &bind_to_slot,
                                    std::vector<uint8_t> &used_slots,
                                    std::vector<uint8_t> *used_extra_or_null,
                                    size_t &budget_remaining) {
    if (!expr_ptr || budget_remaining == 0u) {
        return false;
    }
    --budget_remaining;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            bind_to_slot.find(PackBindingKey(cr.binding));
        if (it == bind_to_slot.end()) {
            return false;
        }
        const size_t slot = it->second;
        if (slot >= proj_node.expressions.size() || !proj_node.expressions[slot] ||
            proj_node.expressions[slot]->return_type != cr.return_type) {
            return false;
        }
        used_slots[slot] = 1u;
        if (used_extra_or_null != nullptr) {
            (*used_extra_or_null)[slot] = 1u;
        }
        expr_ptr = proj_node.expressions[slot]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        const size_t slot = static_cast<size_t>(br.index);
        if (slot >= proj_node.expressions.size() || !proj_node.expressions[slot] ||
            proj_node.expressions[slot]->return_type != br.return_type) {
            return false;
        }
        used_slots[slot] = 1u;
        if (used_extra_or_null != nullptr) {
            (*used_extra_or_null)[slot] = 1u;
        }
        expr_ptr = proj_node.expressions[slot]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child &&
            !SubstituteSingleProjLayerLocal(child, proj_node, bind_to_slot, used_slots,
                                            used_extra_or_null, budget_remaining)) {
            ok = false;
        }
    });
    return ok;
}

bool RemapBoundRefsThroughFilterProjMap(unique_ptr<Expression> &expr_ptr,
                                        const std::vector<idx_t> &pmap) {
    if (!expr_ptr || pmap.empty()) {
        return true;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= pmap.size()) {
            return false;
        }
        br.index = pmap[br.index];
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child && !RemapBoundRefsThroughFilterProjMap(child, pmap)) {
            ok = false;
        }
    });
    return ok;
}

bool IsScalarSipDType(TenzzaDType dt) {
    return dt == TENZZA_DTYPE_I8 || dt == TENZZA_DTYPE_I16 || dt == TENZZA_DTYPE_I32 ||
           dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U8 || dt == TENZZA_DTYPE_U16 ||
           dt == TENZZA_DTYPE_U32 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_F32 ||
           dt == TENZZA_DTYPE_F64 || dt == TENZZA_DTYPE_BOOL;
}

uint64_t E5EstimateFixedDTypeOutBytes(TenzzaDType dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 2ULL;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 3ULL;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 5ULL;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 9ULL;
    case TENZZA_DTYPE_I128:
        return 17ULL;
    default:
        return 128ULL;
    }
}

const char *E5AggVariantEnumToId(int32_t variant_enum) {
    switch (variant_enum) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE:
        return "agg.a0_tree_rle";
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT:
        return "agg.a1_smem_direct";
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL:
        return "agg.a2_smem_spill";
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "agg.a3_compressed_preagg";
    case TENZZA_AGG_VARIANT_A4_GLOBAL_HASH:
        return "agg.a4_global_hash";
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED:
        return "agg.a5_radix_partitioned";
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257:
        return "agg.a6_sort_radix257";
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK:
        return "agg.a7_bloom_topk";
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT:
        return "agg.a8_unordered_limit";
    case TENZZA_AGG_VARIANT_L2_RADIX:
        return "agg.l2_radix";
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT:
        return "agg.l2_radix_bitmask_distinct";
    default:
        return "agg.a4_global_hash";
    }
}

const char *E5AggVariantEnumToFamily(int32_t variant_enum) {
    switch (variant_enum) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE:
        return "ungrouped_fixed_aggregate";
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT:
        return "grouped_fixed_count_topn";
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL:
        return "grouped_agg_smem_spill";
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG:
        return "grouped_agg_compressed_preagg";
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED:
        return "grouped_pair_heavy_agg";
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257:
        return "grouped_agg_sort_radix257";
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK:
        return "grouped_agg_bloom_topk";
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT:
        return "grouped_agg_unordered_limit";
    case TENZZA_AGG_VARIANT_L2_RADIX:
        return "grouped_agg_l2_radix";
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT:
        return "grouped_agg_l2_radix_bitmask";
    default:
        return "grouped_aggregate_scan";
    }
}

} // namespace

bool IsCheckedWideAggInputType(const LogicalType &lt) {
    return lt.id() == LogicalTypeId::HUGEINT ||
           (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(lt) > 28u);
}

bool IsPureCheckedWideSumAvgExtAggNode(const ExecNode &node) {
    if (!node.has_extended_aggs || node.has_grouping_sets || node.has_agg_filters ||
        node.expressions.empty()) {
        return false;
    }
    bool saw_checked_wide = false;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || agg.filter != nullptr ||
            (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(agg.function.name);
        if (lname == "count_star" || (lname == "count" && agg.children.size() <= 1u)) {
            continue;
        }
        if (lname == "sum" || lname == "sum_no_overflow") {
            if (agg.children.size() != 1u || !agg.children[0]) {
                return false;
            }
            if (IsCheckedWideAggInputType(agg.children[0]->return_type)) {
                saw_checked_wide = true;
            }
            continue;
        }
        if (lname == "avg") {
            if (agg.children.size() != 1u || !agg.children[0] ||
                agg.return_type.id() != LogicalTypeId::DOUBLE) {
                return false;
            }
            if (IsCheckedWideAggInputType(agg.children[0]->return_type)) {
                saw_checked_wide = true;
            }
            continue;
        }
        if (lname == "min" || lname == "max") {
            if (agg.children.size() != 1u || !agg.children[0] ||
                agg.children[0]->return_type.id() == LogicalTypeId::INTERVAL) {
                return false;
            }
            continue;
        }
        // Any other extended aggregate (STRING_AGG, LIST, QUANTILE, MEDIAN, ARG_MIN,
        // ARG_MAX, CORR, COVAR, FIRST/LAST/ANY_VALUE, BOOL_*, BIT_*, MODE, etc.).
        return false;
    }
    return saw_checked_wide;
}

DeviceColumn WrapLiftedDictKeyAsTransientDictOnGpu(ExecRuntimeState &state,
                                                   DeviceColumn key_u32_col,
                                                   const LiftedDictKeyRestore &restore,
                                                   uint64_t out_num_groups) {
    if (!restore.active) {
        return key_u32_col;
    }
    if (out_num_groups == 0ULL) {
        return AllocateDeviceColumn(restore.dict_values.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL,
                                    0ULL, true, state.device_id);
    }
    if (restore.dict_card == 0u || restore.dict_values.offsets.Empty() ||
        key_u32_col.dtype != TENZZA_DTYPE_U32 || key_u32_col.data.Empty()) {
        return RestoreLiftedDictKeyColumnOnGpu(state, std::move(key_u32_col), restore,
                                               out_num_groups);
    }

    DeviceColumn td;
    td.logical_type = restore.dict_values.logical_type;
    td.dtype = TENZZA_DTYPE_VARCHAR;
    td.row_count = out_num_groups;
    td.byte_count = restore.dict_values.byte_count;
    td.has_nulls = key_u32_col.has_nulls;
    td.device_id = state.device_id;
    td.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    td.dict_cardinality = restore.dict_card;
    td.dict_is_canonical = true;
    td.dict_is_sorted_lex = false;
    td.data = restore.dict_values.data.Share();
    td.offsets = restore.dict_values.offsets.Share();
    td.lengths = restore.dict_values.lengths.Share();
    if (!key_u32_col.has_nulls) {
        td.dict_codes = key_u32_col.data.Share();
    } else {
        DeviceColumn mapped_u32 =
            BuildMappedDictCodesOnGpu(state, key_u32_col, restore.dict_card, -1, false);
        td.dict_codes = mapped_u32.data.Share();
        if (!key_u32_col.valid_bits.Empty()) {
            td.valid_bits = key_u32_col.valid_bits.Share();
        }
    }
    return td;
}

bool PeelInterleavedProjFilterChain(const ExecNode &agg_node,
                                    const std::vector<PreparedAggItem> &items,
                                    bool synthetic_count,
                                    PeeledProjFilterChain &out) {
    out = PeeledProjFilterChain();
    if (agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }

    std::vector<const ExecNode *> chain_nodes;
    size_t non_trivial_projs = 0u;
    size_t filter_count = 0u;
    bool saw_any_filter = false;
    const ExecNode *cur = agg_node.children[0].get();

    while (cur != nullptr && chain_nodes.size() < 64u) {
        if (cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->children.size() != 1u || !cur->children[0] ||
                cur->expressions.size() != cur->output_bindings.size()) {
                return false;
            }
            const bool trivial_proj = IsTrivialProjForPeel(*cur);
            if (!trivial_proj && non_trivial_projs >= 4u) {
                break;
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i]) {
                    return false;
                }
                CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
                if (cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                    ExprContainsErrorFunction(*cur->expressions[i])) {
                    return false;
                }
            }
            if (!trivial_proj) {
                ++non_trivial_projs;
            }
            if (saw_any_filter) {
                out.has_proj_below_filter = true;
            }
            out.proj_chain.push_back(cur);
            chain_nodes.push_back(cur);
            cur = cur->children[0].get();
        } else if (cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0] || cur->has_qualify_topk ||
                filter_count >= 8u) {
                break;
            }
            for (size_t i = 0u; i < cur->expressions.size(); ++i) {
                if (!cur->expressions[i]) {
                    return false;
                }
                CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
                if (cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                    ExprContainsErrorFunction(*cur->expressions[i])) {
                    return false;
                }
            }
            saw_any_filter = true;
            ++filter_count;
            out.mid_filters.push_back(cur);
            chain_nodes.push_back(cur);
            cur = cur->children[0].get();
        } else {
            break;
        }
    }
    if (cur == nullptr) {
        return false;
    }
    out.base_node = cur;

    const size_t num_keys = agg_node.groups.size();
    const size_t eff_num_aggs = items.size();
    out.inlined_keys.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        out.inlined_keys.push_back(agg_node.groups[k]->Copy());
    }
    out.inlined_aggs.resize(eff_num_aggs);
    if (!synthetic_count) {
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (items[a].has_value_col) {
                const BoundAggregateExpression &agg =
                    agg_node.expressions[a]->Cast<BoundAggregateExpression>();
                out.inlined_aggs[a] = agg.children[0]->Copy();
            }
        }
    }

    // Track whether any FILTER node sits strictly below each chain position so throwing
    // predicates are never evaluated ahead of a lower filter that would eliminate those rows.
    std::vector<uint8_t> filter_below(chain_nodes.size(), 0u);
    bool seen_filter_from_bottom = false;
    for (size_t rev = chain_nodes.size(); rev > 0u; --rev) {
        const size_t idx = rev - 1u;
        filter_below[idx] = seen_filter_from_bottom ? 1u : 0u;
        if (chain_nodes[idx]->kind == ExecNodeKind::FILTER) {
            seen_filter_from_bottom = true;
        }
    }

    // Keep predicate batches ordered bottom-to-top so lower filters precede upper filters.
    std::vector<vector<unique_ptr<Expression>>> pred_batches;
    for (size_t idx = 0u; idx < chain_nodes.size(); ++idx) {
        const ExecNode &op = *chain_nodes[idx];
        if (op.kind == ExecNodeKind::PROJECTION) {
            std::unordered_map<uint64_t, size_t> bind_to_slot;
            bind_to_slot.reserve(op.output_bindings.size());
            for (size_t i = 0u; i < op.output_bindings.size(); ++i) {
                bind_to_slot[PackBindingKey(op.output_bindings[i])] = i;
            }
            std::vector<uint8_t> used_slots(op.expressions.size(), 0u);
            std::vector<uint8_t> used_by_pred(op.expressions.size(), 0u);
            for (size_t k = 0u; k < num_keys; ++k) {
                size_t budget = 64u;
                if (!SubstituteSingleProjLayerLocal(out.inlined_keys[k], op, bind_to_slot,
                                                    used_slots, nullptr, budget)) {
                    return false;
                }
            }
            for (size_t a = 0u; a < eff_num_aggs; ++a) {
                if (out.inlined_aggs[a]) {
                    size_t budget = 64u;
                    if (!SubstituteSingleProjLayerLocal(out.inlined_aggs[a], op, bind_to_slot,
                                                        used_slots, nullptr, budget)) {
                        return false;
                    }
                }
            }
            for (size_t b = 0u; b < pred_batches.size(); ++b) {
                for (size_t pi = 0u; pi < pred_batches[b].size(); ++pi) {
                    size_t budget = 64u;
                    if (!SubstituteSingleProjLayerLocal(pred_batches[b][pi], op, bind_to_slot,
                                                        used_slots, &used_by_pred, budget)) {
                        return false;
                    }
                }
            }
            for (size_t s = 0u; s < op.expressions.size(); ++s) {
                if (used_slots[s] == 0u && op.expressions[s]->CanThrow()) {
                    return false;
                }
                if (filter_below[idx] != 0u && used_by_pred[s] != 0u &&
                    op.expressions[s]->CanThrow()) {
                    return false;
                }
            }
        } else {
            // ExecNodeKind::FILTER: remap BoundReferenceExpression slots through projection_map
            // so all expressions above this filter target its child's column space.
            if (!op.projection_map.empty()) {
                for (size_t k = 0u; k < num_keys; ++k) {
                    if (!RemapBoundRefsThroughFilterProjMap(out.inlined_keys[k],
                                                            op.projection_map)) {
                        return false;
                    }
                }
                for (size_t a = 0u; a < eff_num_aggs; ++a) {
                    if (out.inlined_aggs[a] &&
                        !RemapBoundRefsThroughFilterProjMap(out.inlined_aggs[a],
                                                            op.projection_map)) {
                        return false;
                    }
                }
                for (size_t b = 0u; b < pred_batches.size(); ++b) {
                    for (size_t pi = 0u; pi < pred_batches[b].size(); ++pi) {
                        if (!RemapBoundRefsThroughFilterProjMap(pred_batches[b][pi],
                                                                op.projection_map)) {
                            return false;
                        }
                    }
                }
            }
            vector<unique_ptr<Expression>> batch;
            batch.reserve(op.expressions.size());
            for (size_t i = 0u; i < op.expressions.size(); ++i) {
                if (filter_below[idx] != 0u && op.expressions[i]->CanThrow()) {
                    return false;
                }
                batch.push_back(op.expressions[i]->Copy());
            }
            pred_batches.push_back(std::move(batch));
        }
    }

    // Emit predicates bottom-to-top (lowest filter first).
    for (size_t rev = pred_batches.size(); rev > 0u; --rev) {
        vector<unique_ptr<Expression>> &batch = pred_batches[rev - 1u];
        for (size_t pi = 0u; pi < batch.size(); ++pi) {
            out.peeled_preds.push_back(std::move(batch[pi]));
        }
    }
    return true;
}

bool TryFindMatchingActiveSipBloom(const ExecRuntimeState &state,
                                   const ExecNode &agg_node,
                                   const ExecNode *base_node,
                                   bool use_store_scan,
                                   const std::vector<size_t> &generic_base_col_indices,
                                   const std::vector<uint8_t> &key_is_plain,
                                   const std::vector<idx_t> &plain_key_slots,
                                   const std::vector<LogicalType> &base_types,
                                   const std::vector<TenzzaAggKeySpec> *key_specs_or_null,
                                   const DeviceTable *work_table_or_null,
                                   size_t &matched_bloom_idx_out,
                                   uint32_t &sip_work_col_idx_out) {
    matched_bloom_idx_out = 0u;
    sip_work_col_idx_out = 0u;
    if (state.active_sip_blooms.empty() || agg_node.groups.empty()) {
        return false;
    }
    const size_t num_keys = agg_node.groups.size();
    for (size_t bi = 0u; bi < state.active_sip_blooms.size(); ++bi) {
        const ActiveSipBloomBinding &entry = state.active_sip_blooms[bi];
        if (entry.applied || entry.bloom == nullptr || !IsScalarSipDType(entry.key_dtype)) {
            continue;
        }
        for (size_t k = 0u; k < num_keys; ++k) {
            if (k >= key_is_plain.size() || key_is_plain[k] == 0u ||
                k >= plain_key_slots.size()) {
                continue;
            }
            bool binding_match = false;
            if (k < agg_node.output_bindings.size() &&
                PackBindingKey(agg_node.output_bindings[k]) == entry.probe_binding_key) {
                binding_match = true;
            } else if (agg_node.groups[k] &&
                       agg_node.groups[k]->GetExpressionClass() ==
                           ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr =
                    agg_node.groups[k]->Cast<BoundColumnRefExpression>();
                if (cr.depth == 0 && PackBindingKey(cr.binding) == entry.probe_binding_key) {
                    binding_match = true;
                }
            }
            if (!binding_match && !use_store_scan && base_node != nullptr &&
                plain_key_slots[k] < generic_base_col_indices.size()) {
                const size_t src_c = generic_base_col_indices[plain_key_slots[k]];
                if (src_c < base_node->output_bindings.size() &&
                    PackBindingKey(base_node->output_bindings[src_c]) == entry.probe_binding_key) {
                    binding_match = true;
                }
            }
            if (!binding_match) {
                continue;
            }

            if (work_table_or_null != nullptr && key_specs_or_null != nullptr) {
                if (k >= key_specs_or_null->size()) {
                    continue;
                }
                const uint32_t widx = (*key_specs_or_null)[k].col_idx;
                if (widx >= work_table_or_null->columns.size()) {
                    continue;
                }
                const DeviceColumn &wcol = work_table_or_null->columns[widx];
                if (wcol.IsIndexedStoreRef() ||
                    (wcol.storage_kind != TENZZA_STORAGE_FLAT &&
                     wcol.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) ||
                    wcol.dtype != entry.key_dtype) {
                    continue;
                }
                matched_bloom_idx_out = bi;
                sip_work_col_idx_out = widx;
                return true;
            } else {
                const idx_t slot = plain_key_slots[k];
                if (slot >= base_types.size()) {
                    continue;
                }
                TenzzaDType kdt = TENZZA_DTYPE_I64;
                if (!TryMapLogicalTypeToBridgeDType(base_types[slot], kdt) ||
                    kdt != entry.key_dtype) {
                    continue;
                }
                matched_bloom_idx_out = bi;
                sip_work_col_idx_out = 0u;
                return true;
            }
        }
    }
    return false;
}

bool RunFusedE5AggWithRetry(ExecRuntimeState &state,
                            const DeviceTable &work_table,
                            const std::vector<TenzzaAggKeySpec> &key_specs,
                            const std::vector<TenzzaAggSpec> &agg_specs,
                            const std::vector<LogicalType> &out_agg_types,
                            const std::vector<TenzzaDType> &out_agg_dtypes,
                            const std::vector<uint64_t> &out_agg_varchar_caps,
                            int32_t variant_hint,
                            const GroupedAggExecOptions *opts_or_null,
                            const TenzzaAggFusedExprInput *fused_expr_or_null,
                            const std::vector<LogicalType> *fused_key_types_or_null,
                            const std::vector<TenzzaDType> *fused_key_dtypes_or_null,
                            const E5FusedSipDispatchOptions &e5_opts,
                            std::vector<DeviceColumn> &out_key_cols,
                            std::vector<DeviceColumn> &out_agg_cols,
                            TenzzaAggResultDesc &final_res,
                            bool *sip_applied_out,
                            bool *unsupported_out) {
    if (sip_applied_out != nullptr) {
        *sip_applied_out = false;
    }
    if (unsupported_out != nullptr) {
        *unsupported_out = false;
    }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAggFused()) {
        if (unsupported_out != nullptr) {
            *unsupported_out = true;
        }
        return false;
    }

    const GroupedAggExecOptions default_opts;
    const GroupedAggExecOptions &opts = opts_or_null ? *opts_or_null : default_opts;

    std::vector<uint8_t> nonkey_col(work_table.columns.size(), 0u);
    for (size_t a = 0u; a < agg_specs.size(); ++a) {
        const bool has_inline_a =
            (fused_expr_or_null != nullptr &&
             fused_expr_or_null->agg_progs_or_null != nullptr &&
             fused_expr_or_null->agg_progs_or_null[a] != nullptr) ||
            (agg_specs[a].has_expr_input != 0u && agg_specs[a].expr_input_or_null != nullptr);
        if (!has_inline_a && agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
            agg_specs[a].value_col_idx < nonkey_col.size()) {
            nonkey_col[agg_specs[a].value_col_idx] = 1u;
        }
    }

    // Preserve VARCHAR_DICT_REF and canonical VARCHAR_DICT_TRANSIENT keys zero-copy for E5
    // `DictCodeU32` (never eagerly flattening dict keys like legacy grouped-agg retry).
    std::vector<DeviceColumn> mat_holders(work_table.columns.size());
    std::vector<const DeviceColumn *> eff_cols(work_table.columns.size(), nullptr);
    std::vector<TenzzaColumnView> work_views;
    work_views.reserve(work_table.columns.size());
    bool has_transient_dict_key = false;

    for (size_t a = 0u; a < out_agg_dtypes.size(); ++a) {
        if (IsNativeNestedDType(out_agg_dtypes[a])) {
            if (unsupported_out != nullptr) {
                *unsupported_out = true;
            }
            return false;
        }
    }
    for (size_t c = 0u; c < work_table.columns.size(); ++c) {
        const DeviceColumn &col = work_table.columns[c];
        if (col.IsNativeNested()) {
            if (unsupported_out != nullptr) {
                *unsupported_out = true;
            }
            return false;
        }
        if (col.IsTransientDict()) {
            // Preserve canonical transient dict keys on compact dict codes even under
            // disable_specializations (clean fallback on TENZZA_AGG_ERR_UNSUPPORTED below).
            if (nonkey_col[c] != 0u) {
                mat_holders[c] = MaterializeTransientDictToFlatOnGpu(col, state.device_id);
                eff_cols[c] = &mat_holders[c];
                work_views.push_back(mat_holders[c].MakeView());
            } else if (!col.dict_is_canonical || !col.dict_valid_bits.Empty()) {
                DeviceColumn canon = CanonicalizeTransientDictOnGpu(col, state.device_id);
                if (canon.IsTransientDict() && canon.dict_is_canonical &&
                    canon.dict_valid_bits.Empty()) {
                    mat_holders[c] = std::move(canon);
                    eff_cols[c] = &mat_holders[c];
                    work_views.push_back(mat_holders[c].MakeView());
                    has_transient_dict_key = true;
                } else {
                    mat_holders[c] = MaterializeTransientDictToFlatOnGpu(canon, state.device_id);
                    eff_cols[c] = &mat_holders[c];
                    work_views.push_back(mat_holders[c].MakeView());
                }
            } else {
                eff_cols[c] = &col;
                work_views.push_back(col.MakeView());
                has_transient_dict_key = true;
            }
        } else if (col.IsIndexedStoreRef() &&
                   (fused_expr_or_null != nullptr || nonkey_col[c] != 0u ||
                    !col.CanUseIndexedFlexStr())) {
            mat_holders[c] = MaterializeStoreRefToFlatOnGpu(col, state.device_id);
            eff_cols[c] = &mat_holders[c];
            work_views.push_back(mat_holders[c].MakeView());
        } else {
            eff_cols[c] = &col;
            work_views.push_back(col.MakeViewAllowIndexed());
        }
    }

    TenzzaTableDesc work_desc;
    std::memset(&work_desc, 0, sizeof(work_desc));
    work_desc.num_cols = static_cast<uint32_t>(work_views.size());
    work_desc.row_count = work_table.row_count;
    work_desc.cols = work_views.empty() ? nullptr : &work_views[0];

    int32_t eff_variant_hint = variant_hint;
    if (key_specs.empty() && eff_variant_hint != TENZZA_AGG_VARIANT_AUTO &&
        eff_variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE) {
        eff_variant_hint = TENZZA_AGG_VARIANT_AUTO;
    }
    const bool eff_has_limit = opts.has_limit && !state.disable_specializations;

    TenzzaAggPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.variant_hint = eff_variant_hint;
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.num_aggs = static_cast<uint32_t>(agg_specs.size());
    plan.has_limit = eff_has_limit ? 1u : 0u;
    plan.limit_k = eff_has_limit ? opts.limit_k : 0ULL;
    plan.offset_m = eff_has_limit ? opts.offset_m : 0ULL;
    plan.order_by_agg_idx =
        eff_has_limit ? opts.order_by_agg_idx : std::numeric_limits<uint32_t>::max();
    plan.order_desc = (eff_has_limit && opts.order_desc) ? 1u : 0u;
    plan._pad[0] = eff_has_limit ? opts.sec_tiebreak_flags : 0u;
    plan._pad[1] = eff_has_limit ? opts.sec_tiebreak_key_idx : 0u;
    plan.d_global_filter_bitmask_or_null =
        work_table.has_filter_bitmask ? work_table.filter_bitmask.As<uint64_t>() : nullptr;
    plan.keys = key_specs.empty() ? nullptr : &key_specs[0];
    plan.aggs = agg_specs.empty() ? nullptr : &agg_specs[0];

    const uint64_t eff_input_rows =
        (work_table.has_filter_bitmask && work_table.has_filter_surviving_count &&
         work_table.filter_surviving_count <= work_table.row_count)
            ? work_table.filter_surviving_count
            : work_table.row_count;
    const uint64_t max_possible_groups =
        (plan.num_keys == 0u) ? 1ULL : std::max<uint64_t>(1ULL, eff_input_rows);
    const bool limit_bounds_output =
        eff_has_limit && opts.limit_k > 0ULL &&
        (eff_variant_hint == TENZZA_AGG_VARIANT_AUTO ||
         eff_variant_hint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK ||
         eff_variant_hint == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT);

    bool all_fixed_out = true;
    uint64_t out_bpg = 0ULL;
    for (uint32_t k = 0u; k < plan.num_keys; ++k) {
        const bool has_inline_k =
            (fused_expr_or_null != nullptr && fused_expr_or_null->key_progs_or_null != nullptr &&
             fused_expr_or_null->key_progs_or_null[k] != nullptr);
        const TenzzaDType kdt =
            has_inline_k
                ? ((fused_key_dtypes_or_null != nullptr && k < fused_key_dtypes_or_null->size())
                       ? (*fused_key_dtypes_or_null)[k]
                       : static_cast<TenzzaDType>(
                             fused_expr_or_null->key_progs_or_null[k]->output_dtype))
                : eff_cols[key_specs[k].col_idx]->dtype;
        if (kdt == TENZZA_DTYPE_VARCHAR) {
            all_fixed_out = false;
        }
        out_bpg += E5EstimateFixedDTypeOutBytes(kdt);
    }
    for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
        const TenzzaDType adt = out_agg_dtypes[a];
        if (adt == TENZZA_DTYPE_VARCHAR) {
            all_fixed_out = false;
        }
        out_bpg += E5EstimateFixedDTypeOutBytes(adt);
    }

    uint64_t cap_groups = 1ULL;
    if (plan.num_keys == 0u) {
        cap_groups = 1ULL;
    } else if (limit_bounds_output) {
        cap_groups = std::min<uint64_t>(max_possible_groups, opts.limit_k);
    } else {
        const uint64_t default_cap =
            (eff_input_rows >= 10000000ULL && all_fixed_out)
                ? 6291456ULL
                : ((eff_input_rows >= 2000000ULL) ? 4194304ULL : 1048576ULL);
        cap_groups = ComputeSafeHighCardGroupCap(state.device_id, eff_input_rows,
                                                 opts.estimated_ndv, eff_has_limit, plan.num_keys,
                                                 plan.num_aggs, all_fixed_out, out_bpg,
                                                 default_cap, 64ULL);
    }
    if (plan.num_keys > 0u && eff_input_rows >= 262144ULL && plan.partition_bits == 0u) {
        const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
        if (hw.unified_memory || hw.l2_cache_bytes <= (32ULL << 20)) {
            const uint64_t est_g = (opts.estimated_ndv > 0ULL) ? opts.estimated_ndv : cap_groups;
            const uint32_t slot_b = static_cast<uint32_t>(std::max<uint64_t>(24ULL, out_bpg + 16ULL));
            if (ShouldUseL2RadixAgg(hw, est_g, slot_b)) {
                plan.partition_bits = SelectAdaptiveL2RadixPartBits(hw, est_g, slot_b, 4u, 8u);
            }
        }
    }

    const ::TenzzaJoinBloomFilterHandle *active_sip = e5_opts.sip_bloom_or_null;
    const uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    const uint64_t kInitVarcharCap = 256ULL << 20;
    uint64_t varchar_out_boost = 1ULL;
    bool saw_any_out_varchar = false;

    TenzzaAggFusedExprInput empty_fused;
    std::memset(&empty_fused, 0, sizeof(empty_fused));
    const TenzzaAggFusedExprInput *eff_fused_ptr =
        (fused_expr_or_null != nullptr)
            ? fused_expr_or_null
            : (e5_opts.prefer_e5_fused_api ? &empty_fused : nullptr);

    for (int attempt = 0; attempt < 24; ++attempt) {
        if (attempt > 0) {
            plan.ndv_hint = cap_groups;
        } else if (opts.estimated_ndv > 0ULL) {
            plan.ndv_hint = std::min<uint64_t>(max_possible_groups, opts.estimated_ndv);
        } else {
            plan.ndv_hint = 0ULL;
        }

        auto compute_varchar_out_cap = [&](const DeviceColumn *src_col_or_null,
                                           uint64_t explicit_cap) -> uint64_t {
            const bool src_has_exact =
                (src_col_or_null != nullptr && !src_col_or_null->IsStoreRef() &&
                 src_col_or_null->byte_count > 0ULL);
            const uint64_t base_per_group = 128ULL;
            uint64_t est = (cap_groups <= kMaxFlatVarcharCap / base_per_group)
                               ? std::max<uint64_t>(1048576ULL, cap_groups * base_per_group)
                               : kMaxFlatVarcharCap;
            const uint64_t boost_cap =
                (varchar_out_boost <= kMaxFlatVarcharCap / kInitVarcharCap)
                    ? (kInitVarcharCap * varchar_out_boost)
                    : kMaxFlatVarcharCap;
            if (varchar_out_boost == 1ULL) {
                if (est > kInitVarcharCap) {
                    est = kInitVarcharCap;
                }
            } else {
                const uint64_t scaled = (est <= kMaxFlatVarcharCap / varchar_out_boost)
                                            ? (est * varchar_out_boost)
                                            : kMaxFlatVarcharCap;
                est = std::min<uint64_t>(scaled, boost_cap);
            }
            if (src_has_exact) {
                const uint64_t exact_cap = std::max<uint64_t>(
                    16ULL, (explicit_cap > 0ULL) ? explicit_cap : src_col_or_null->byte_count);
                if (varchar_out_boost >= 64ULL ||
                    (!limit_bounds_output && exact_cap <= kInitVarcharCap)) {
                    return std::min<uint64_t>(kMaxFlatVarcharCap, exact_cap);
                }
                return std::max<uint64_t>(16ULL, std::min<uint64_t>(exact_cap, est));
            }
            return std::max<uint64_t>(16ULL, std::min<uint64_t>(kMaxFlatVarcharCap, est));
        };

        bool any_out_varchar = false;
        uint64_t max_vcap_allocated = 0ULL;

        out_key_cols.clear();
        std::vector<TenzzaColumnView> out_key_views;
        if (plan.num_keys > 0u) {
            out_key_cols.reserve(plan.num_keys);
            out_key_views.reserve(plan.num_keys);
            for (uint32_t k = 0u; k < plan.num_keys; ++k) {
                const bool has_inline_k =
                    (fused_expr_or_null != nullptr &&
                     fused_expr_or_null->key_progs_or_null != nullptr &&
                     fused_expr_or_null->key_progs_or_null[k] != nullptr);
                if (has_inline_k) {
                    const LogicalType &kltype =
                        (fused_key_types_or_null != nullptr &&
                         k < fused_key_types_or_null->size())
                            ? (*fused_key_types_or_null)[k]
                            : LogicalType::BIGINT;
                    const TenzzaDType kdt =
                        (fused_key_dtypes_or_null != nullptr &&
                         k < fused_key_dtypes_or_null->size())
                            ? (*fused_key_dtypes_or_null)[k]
                            : static_cast<TenzzaDType>(
                                  fused_expr_or_null->key_progs_or_null[k]->output_dtype);
                    out_key_cols.push_back(AllocateDeviceColumn(kltype, kdt, cap_groups, 0ULL,
                                                                true, state.device_id));
                    out_key_views.push_back(out_key_cols.back().MakeMutableView());
                    continue;
                }
                const DeviceColumn &src_k = *eff_cols[key_specs[k].col_idx];
                uint64_t vcap = 0ULL;
                if (src_k.dtype == TENZZA_DTYPE_VARCHAR) {
                    any_out_varchar = true;
                    vcap = compute_varchar_out_cap(&src_k, 0ULL);
                    if (vcap > max_vcap_allocated) {
                        max_vcap_allocated = vcap;
                    }
                }
                out_key_cols.push_back(AllocateDeviceColumn(src_k.logical_type, src_k.dtype,
                                                            cap_groups, vcap, true,
                                                            state.device_id));
                out_key_views.push_back(out_key_cols.back().MakeMutableView());
            }
        }

        out_agg_cols.clear();
        std::vector<TenzzaColumnView> out_agg_views;
        out_agg_cols.reserve(plan.num_aggs);
        out_agg_views.reserve(plan.num_aggs);
        for (uint32_t a = 0u; a < plan.num_aggs; ++a) {
            uint64_t avcap = 0ULL;
            if (out_agg_dtypes[a] == TENZZA_DTYPE_VARCHAR) {
                any_out_varchar = true;
                const bool has_inline_a =
                    (fused_expr_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null != nullptr &&
                     fused_expr_or_null->agg_progs_or_null[a] != nullptr);
                const DeviceColumn *src_a =
                    (!has_inline_a && agg_specs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                     agg_specs[a].value_col_idx < eff_cols.size())
                        ? eff_cols[agg_specs[a].value_col_idx]
                        : nullptr;
                avcap = compute_varchar_out_cap(src_a, out_agg_varchar_caps[a]);
                if (avcap > max_vcap_allocated) {
                    max_vcap_allocated = avcap;
                }
            }
            out_agg_cols.push_back(AllocateDeviceColumn(out_agg_types[a], out_agg_dtypes[a],
                                                        cap_groups, avcap, true,
                                                        state.device_id));
            out_agg_views.push_back(out_agg_cols.back().MakeMutableView());
        }

        std::memset(&final_res, 0, sizeof(final_res));
        final_res.capacity_groups = cap_groups;
        final_res.out_key_cols = out_key_views.empty() ? nullptr : &out_key_views[0];
        final_res.out_agg_cols = out_agg_views.empty() ? nullptr : &out_agg_views[0];

        const bool using_sip = (active_sip != nullptr);
        const int32_t rc =
            using_sip
                ? DispatchAggEvalFusedSip(work_desc, plan, eff_fused_ptr, active_sip,
                                          e5_opts.sip_key_col_idx, final_res, state.device_id)
                : ((eff_fused_ptr != nullptr)
                       ? api.agg_eval_fused(&work_desc, &plan, eff_fused_ptr, &final_res,
                                            state.device_id)
                       : api.agg_eval(&work_desc, &plan, &final_res, state.device_id));

        if (any_out_varchar) {
            saw_any_out_varchar = true;
        }
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
            const bool varchar_shortage =
                any_out_varchar &&
                ((final_res.out_num_groups > 0ULL && final_res.out_num_groups <= cap_groups) ||
                 limit_bounds_output);
            if (varchar_shortage) {
                if (max_vcap_allocated < kMaxFlatVarcharCap && varchar_out_boost < 4096ULL) {
                    varchar_out_boost *= 2ULL;
                    continue;
                }
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded 32-bit capacity");
            }
            uint64_t next_cap = std::max<uint64_t>(cap_groups * 2ULL, final_res.out_num_groups);
            if (next_cap <= cap_groups) {
                next_cap = cap_groups + 1024ULL;
            }
            if (next_cap > max_possible_groups && max_possible_groups > cap_groups) {
                next_cap = max_possible_groups;
            }
            if (next_cap <= cap_groups) {
                if (any_out_varchar) {
                    throw FlatVarcharOverflowException(
                        "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output buffer too small");
                }
                ThrowOnAggStatus(rc);
            }
            cap_groups = next_cap;
            continue;
        }
        if (rc == TENZZA_AGG_ERR_UNSUPPORTED) {
            if (using_sip) {
                // E5 declined the SIP bloom pushdown; NEVER mark applied = true.
                active_sip = nullptr;
                if (e5_opts.sip_only_entry) {
                    if (unsupported_out != nullptr) {
                        *unsupported_out = true;
                    }
                    return false;
                }
                continue;
            }
            if (has_transient_dict_key) {
                for (size_t c = 0u; c < work_table.columns.size(); ++c) {
                    if (eff_cols[c] != nullptr && eff_cols[c]->IsTransientDict()) {
                        mat_holders[c] =
                            MaterializeTransientDictToFlatOnGpu(*eff_cols[c], state.device_id);
                        eff_cols[c] = &mat_holders[c];
                        work_views[c] = mat_holders[c].MakeView();
                    }
                }
                has_transient_dict_key = false;
                continue;
            }
            if (unsupported_out != nullptr) {
                *unsupported_out = true;
            }
            return false;
        }
        if (rc != TENZZA_AGG_OK) {
            ThrowOnAggStatus(rc);
        }

        if (using_sip && sip_applied_out != nullptr) {
            *sip_applied_out = true;
        }
        const uint64_t out_n = final_res.out_num_groups;
        for (size_t k = 0u; k < out_key_cols.size(); ++k) {
            out_key_cols[k].row_count = out_n;
            out_key_cols[k].byte_count = out_key_views[k].byte_count;
            out_key_cols[k].has_nulls = (out_key_views[k].has_nulls != 0u);
            if (out_key_cols[k].dtype == TENZZA_DTYPE_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_key_cols[k], state.device_id);
            }
        }
        for (size_t a = 0u; a < out_agg_cols.size(); ++a) {
            out_agg_cols[a].row_count = out_n;
            out_agg_cols[a].byte_count = out_agg_views[a].byte_count;
            out_agg_cols[a].has_nulls = (out_agg_views[a].has_nulls != 0u);
            if (out_agg_cols[a].dtype == TENZZA_DTYPE_VARCHAR) {
                EnsureVarcharLengthsOnGpu(out_agg_cols[a], state.device_id);
            }
        }

        if (state.profiler != nullptr) {
            state.profiler->RecordNdvOnActiveNode(opts.estimated_ndv, out_n);
        }
        if (final_res.spill_triggered != 0u) {
            state.RecordVariant("agg.a2_smem_spill", "grouped_agg_smem_spill");
        }
        state.RecordVariant(E5AggVariantEnumToId(final_res.executed_variant),
                            E5AggVariantEnumToFamily(final_res.executed_variant));
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    if (saw_any_out_varchar) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: grouped aggregation flat VARCHAR output exceeded maximum resize attempts");
    }
    ThrowOnAggStatus(TENZZA_AGG_ERR_BUFFER_TOO_SMALL);
    return false;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
