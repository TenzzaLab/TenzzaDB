// SPDX-License-Identifier: Apache-2.0
// GpuColumnStore scan filter selection, late-materialization scan/filter, and fused store-scan projection.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_chunked_filter_proj.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

#ifdef TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

const std::vector<uint8_t> *SwapFilterColEncHintsTls(const std::vector<uint8_t> *next);

} // namespace ops_detail

namespace {

enum StoreFilterColEnc : uint8_t {
    STORE_FENC_UNKNOWN = 0u,
    STORE_FENC_FIXED_CONST_RLE = 1u,
    STORE_FENC_FIXED_BITPACKED = 2u,
    STORE_FENC_FIXED_FLAT = 3u,
    STORE_FENC_VARCHAR_DICT = 4u,
    STORE_FENC_VARCHAR_RAW_FSST = 5u
};

class ScopedStoreFilterEncHints {
public:
    explicit ScopedStoreFilterEncHints(const std::vector<uint8_t> *hints)
        : prev_(ops_detail::SwapFilterColEncHintsTls(hints)) {}
    ~ScopedStoreFilterEncHints() { ops_detail::SwapFilterColEncHintsTls(prev_); }

private:
    ScopedStoreFilterEncHints(const ScopedStoreFilterEncHints &) = delete;
    ScopedStoreFilterEncHints &operator=(const ScopedStoreFilterEncHints &) = delete;
    const std::vector<uint8_t> *prev_;
};

uint8_t ClassifyTzdbFilterColEncoding(const TzdbTableHandle &tz, const StoreColSpec &sp) {
    if (sp.is_row_id || sp.cidx >= tz.num_cols()) {
        return STORE_FENC_UNKNOWN;
    }
    const uint32_t nrgs = tz.rg_count();
    if (nrgs == 0u) {
        return STORE_FENC_UNKNOWN;
    }
    if (sp.is_varchar) {
        bool any_rg = false;
        bool all_dict = true;
        for (uint32_t rg = 0u; rg < nrgs; ++rg) {
            const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
            if (cd.row_count == 0u) {
                continue;
            }
            any_rg = true;
            if (cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT &&
                cd.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT &&
                cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                all_dict = false;
                break;
            }
        }
        return (any_rg && all_dict) ? STORE_FENC_VARCHAR_DICT : STORE_FENC_VARCHAR_RAW_FSST;
    }
    bool any_rg = false;
    bool all_const_rle = true;
    bool any_bitpacked = false;
    bool any_raw = false;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(sp.cidx, rg);
        if (cd.row_count == 0u) {
            continue;
        }
        any_rg = true;
        if (cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE) {
            continue;
        }
        all_const_rle = false;
        if (cd.inner_codec == TZDB_INNER_FOR_BP || cd.inner_codec == TZDB_INNER_DELTA_FOR_BP ||
            cd.inner_codec == TZDB_INNER_DICT_BP || cd.inner_codec == TZDB_INNER_BYTE_SPLIT ||
            cd.inner_codec == TZDB_INNER_DICT_BYTE_SPLIT ||
            cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
            any_bitpacked = true;
        } else {
            any_raw = true;
        }
    }
    if (!any_rg) {
        return STORE_FENC_UNKNOWN;
    }
    if (all_const_rle) {
        return STORE_FENC_FIXED_CONST_RLE;
    }
    if (any_bitpacked && !any_raw) {
        return STORE_FENC_FIXED_BITPACKED;
    }
    return STORE_FENC_FIXED_FLAT;
}

} // namespace

namespace ops_detail {

// Collects minimal filter column specs/bindings and normalized predicate expressions from a
// StoreScan (table_filters + scan expressions + optional stacked FILTER node).
bool CollectStoreScanFilterSpecsAndPreds(const StoreScanSource &src, const ExecNode &scan_node,
                                         const ExecNode *extra_filter_or_null,
                                         const std::vector<StoreColSpec> &scan_out_specs,
                                         std::vector<StoreColSpec> &filter_specs,
                                         vector<ColumnBinding> &filter_bindings,
                                         vector<unique_ptr<Expression>> &all_preds,
                                         std::vector<uint8_t> &filter_slot_used) {
    filter_specs.clear();
    filter_bindings.clear();
    all_preds.clear();
    filter_slot_used.clear();

    const bool has_tf = (scan_node.table_filters && !scan_node.table_filters->filters.empty());
    const bool has_scan_exprs = !scan_node.expressions.empty();
    const bool has_extra_exprs =
        (extra_filter_or_null != nullptr && !extra_filter_or_null->expressions.empty());
    if (!has_tf && !has_scan_exprs && !has_extra_exprs) {
        return true;
    }

    const bool pushdown_proj = scan_node.table_function.projection_pushdown;

    // Build a minimal filter_table containing ONLY the columns referenced by predicates.
    std::unordered_map<idx_t, idx_t> scan_out_ref_to_fslot;
    std::unordered_map<idx_t, idx_t> tf_rel_to_fslot;

    auto add_filter_col = [&](const StoreColSpec &sp, const ColumnBinding &cb) -> idx_t {
        const idx_t slot = static_cast<idx_t>(filter_specs.size());
        filter_specs.push_back(sp);
        filter_bindings.push_back(cb);
        return slot;
    };

    const idx_t kDummyTableIdx = std::numeric_limits<idx_t>::max();

    // 1. Convert DuckDB TableFilterSet entries into GPU predicate expressions.
    if (has_tf) {
        for (auto it = scan_node.table_filters->filters.begin();
             it != scan_node.table_filters->filters.end(); ++it) {
            if (!it->second) {
                continue;
            }
            if (IsTableFilterNoOpOptional(*it->second, 0)) {
                continue;
            }
            if (!IsTableFilterGpuExprSafe(*it->second, 0)) {
                return false;
            }
            const idx_t rel_col = it->first;
            if (rel_col >= scan_node.column_ids.size()) {
                return false;
            }
            StoreColSpec sp;
            if (!TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) || sp.is_row_id) {
                return false;
            }
            idx_t fslot = 0;
            std::unordered_map<idx_t, idx_t>::const_iterator fit = tf_rel_to_fslot.find(rel_col);
            if (fit != tf_rel_to_fslot.end()) {
                fslot = fit->second;
            } else {
                fslot = add_filter_col(sp, ColumnBinding(kDummyTableIdx, filter_specs.size()));
                tf_rel_to_fslot[rel_col] = fslot;
            }
            unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(sp.logical_type, fslot);
            bool tf_noop = false;
            unique_ptr<Expression> fexpr =
                TableFilterToGpuExpression(*it->second, *ref, 0, tf_noop);
            if (tf_noop) {
                continue;
            }
            if (!fexpr) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*fexpr);
            all_preds.push_back(std::move(fexpr));
        }
    }

    // 2. Clone & remap residual scan expressions (BoundReferenceExpression -> filter_table slot).
    if (has_scan_exprs) {
        std::unordered_set<uint64_t> dummy_b;
        std::unordered_set<idx_t> ref_idxs;
        bool bad = false;
        for (size_t i = 0; i < scan_node.expressions.size(); ++i) {
            if (!scan_node.expressions[i] ||
                !CollectExprRefsRecursive(*scan_node.expressions[i], dummy_b, ref_idxs, bad) ||
                bad || !dummy_b.empty()) {
                return false;
            }
        }
        for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin(); it != ref_idxs.end();
             ++it) {
            const idx_t scan_out_col = *it;
            StoreColSpec sp;
            if (!pushdown_proj) {
                if (!TryResolveStoreColByPrimaryIdx(src, scan_out_col, sp) || sp.is_row_id) {
                    return false;
                }
            } else if (!scan_node.projection_ids.empty()) {
                if (scan_out_col >= scan_node.projection_ids.size()) {
                    return false;
                }
                const idx_t rel_col = scan_node.projection_ids[scan_out_col];
                if (rel_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[rel_col], sp) ||
                    sp.is_row_id) {
                    return false;
                }
            } else {
                if (scan_out_col >= scan_node.column_ids.size() ||
                    !TryResolveStoreColSpec(src, scan_node.column_ids[scan_out_col], sp) ||
                    sp.is_row_id) {
                    return false;
                }
            }
            const idx_t fslot =
                add_filter_col(sp, ColumnBinding(kDummyTableIdx, filter_specs.size()));
            scan_out_ref_to_fslot[scan_out_col] = fslot;
        }
        for (size_t i = 0; i < scan_node.expressions.size(); ++i) {
            unique_ptr<Expression> cp = scan_node.expressions[i]->Copy();
            if (!RemapBoundRefsInPlace(*cp, scan_out_ref_to_fslot)) {
                return false;
            }
            all_preds.push_back(std::move(cp));
        }
    }

    // 3. Collect BoundColumnRefExpression predicates from optional stacked FILTER node.
    if (has_extra_exprs) {
        std::unordered_map<uint64_t, size_t> scan_bind_to_out;
        for (size_t i = 0; i < scan_node.output_bindings.size() && i < scan_out_specs.size(); ++i) {
            scan_bind_to_out[PackBindingKey(scan_node.output_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> extra_binds;
        std::unordered_set<idx_t> extra_refs;
        bool bad = false;
        for (size_t i = 0; i < extra_filter_or_null->expressions.size(); ++i) {
            if (!extra_filter_or_null->expressions[i] ||
                !CollectExprRefsRecursive(*extra_filter_or_null->expressions[i], extra_binds,
                                          extra_refs, bad) ||
                bad || !extra_refs.empty()) {
                return false;
            }
        }
        for (std::unordered_set<uint64_t>::const_iterator it = extra_binds.begin();
             it != extra_binds.end(); ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator oit = scan_bind_to_out.find(*it);
            if (oit == scan_bind_to_out.end()) {
                return false;
            }
            const size_t out_i = oit->second;
            if (scan_out_specs[out_i].is_row_id) {
                return false;
            }
            (void)add_filter_col(scan_out_specs[out_i], scan_node.output_bindings[out_i]);
        }
        for (size_t i = 0; i < extra_filter_or_null->expressions.size(); ++i) {
            all_preds.push_back(extra_filter_or_null->expressions[i]->Copy());
        }
    }

    if (all_preds.empty()) {
        return true;
    }

    // Prune provably redundant top-level `col IS NOT NULL` predicates (implied by another strict
    // predicate on the same physical column or proven non-null across all `.tzdb` RowGroups) so
    // single-predicate compressed string scans avoid unnecessary VM conjunction passes.
    {
        std::unordered_map<uint64_t, uint64_t> fbind_to_cidx;
        fbind_to_cidx.reserve(filter_bindings.size());
        std::vector<uint64_t> fslot_to_cidx(filter_specs.size(), 0ULL);
        std::unordered_set<uint64_t> all_valid_cidxs;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            const uint64_t ck = static_cast<uint64_t>(filter_specs[i].cidx);
            fslot_to_cidx[i] = ck;
            if (i < filter_bindings.size()) {
                fbind_to_cidx[PackBindingKey(filter_bindings[i])] = ck;
            }
            if (src.tz && filter_specs[i].cidx < src.tz->num_cols() &&
                all_valid_cidxs.find(ck) == all_valid_cidxs.end()) {
                bool all_valid = true;
                const uint32_t nrgs = src.tz->rg_count();
                for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                    const TzdbChunkDesc &cd = src.tz->chunk(filter_specs[i].cidx, rg);
                    if (cd.row_count > 0u && cd.validity_mode != TZDB_VAL_ALL_VALID) {
                        all_valid = false;
                        break;
                    }
                }
                if (all_valid) {
                    all_valid_cidxs.insert(ck);
                }
            }
        }
        PruneRedundantIsNotNullPreds(all_preds, fbind_to_cidx, fslot_to_cidx, all_valid_cidxs);
        if (src.tz && !all_preds.empty()) {
            PruneTautologicalTzdbPreds(*src.tz, filter_specs, filter_bindings, all_preds);
        }
        if (all_preds.empty()) {
            return true;
        }
    }

    // Track which `filter_specs` slots are still referenced by surviving predicates after
    // IS-NOT-NULL & ZoneMap tautology pruning so eliminated filter columns are never loaded.
    filter_slot_used.assign(filter_specs.size(), 1u);
    {
        std::unordered_map<uint64_t, size_t> fbind_to_slot;
        fbind_to_slot.reserve(filter_bindings.size());
        for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
            fbind_to_slot[PackBindingKey(filter_bindings[i])] = i;
        }
        std::unordered_set<uint64_t> ref_binds;
        std::unordered_set<idx_t> ref_idxs;
        bool bad_refs = false;
        for (size_t i = 0u; i < all_preds.size() && !bad_refs; ++i) {
            if (all_preds[i] &&
                !CollectExprRefsRecursive(*all_preds[i], ref_binds, ref_idxs, bad_refs)) {
                bad_refs = true;
            }
        }
        if (!bad_refs) {
            std::vector<uint8_t> used(filter_specs.size(), 0u);
            bool all_mapped = true;
            for (std::unordered_set<uint64_t>::const_iterator it = ref_binds.begin();
                 it != ref_binds.end(); ++it) {
                std::unordered_map<uint64_t, size_t>::const_iterator sit = fbind_to_slot.find(*it);
                if (sit == fbind_to_slot.end() || sit->second >= used.size()) {
                    all_mapped = false;
                    break;
                }
                used[sit->second] = 1u;
            }
            for (std::unordered_set<idx_t>::const_iterator it = ref_idxs.begin();
                 all_mapped && it != ref_idxs.end(); ++it) {
                if (*it >= used.size()) {
                    all_mapped = false;
                    break;
                }
                used[*it] = 1u;
            }
            if (all_mapped) {
                filter_slot_used = std::move(used);
            }
        }
    }
    return true;
}

// Evaluates all pushed table_filters, scan residual expressions, and optional stacked FILTER node
// over ONLY the filter-referenced GpuColumnStore columns, producing a compact selection vector.
bool TryEvalStoreScanFiltersToSelection(
    ExecRuntimeState &state, const StoreScanSource &src, const ExecNode &scan_node,
    const ExecNode *extra_filter_or_null,
    const std::vector<StoreColSpec> &scan_out_specs,
    std::unordered_map<uint32_t, DeviceColumn> &resident_refs,
    bool &has_selection_out, DeviceBuffer &d_surv_ids_out, uint64_t &surviving_out,
    DeviceColumn *pred_out_or_null, bool skip_select_nonzero,
    bool allow_varchar_lazy_mask, bool defer_select_nonzero_for_lazy_mask,
    DeviceBuffer *bitmask_out_or_null) {
    has_selection_out = false;
    surviving_out = src.total_rows;
    if (bitmask_out_or_null != nullptr) {
        bitmask_out_or_null->Reset();
    }

    std::vector<StoreColSpec> filter_specs;
    vector<ColumnBinding> filter_bindings;
    vector<unique_ptr<Expression>> all_preds;
    std::vector<uint8_t> filter_slot_used;
    if (!CollectStoreScanFilterSpecsAndPreds(src, scan_node, extra_filter_or_null, scan_out_specs,
                                             filter_specs, filter_bindings, all_preds,
                                             filter_slot_used)) {
        return false;
    }
    auto try_live_sip_mode_f0 = [&](const DeviceTable &ftbl,
                                    const DeviceBuffer *in_bits) -> bool {
        if (state.active_sip_blooms.empty() || state.disable_specializations ||
            !state.forced_variant.empty() || src.total_rows < 32768ULL ||
            (bitmask_out_or_null == nullptr && pred_out_or_null != nullptr)) {
            return false;
        }
        for (size_t bi = state.active_sip_blooms.size(); bi > 0u; --bi) {
            ActiveSipBloomBinding &entry = state.active_sip_blooms[bi - 1u];
            if (entry.applied || !entry.bloom || entry.bloom->device_id != state.device_id) continue;
            for (size_t s = 0u; s < scan_node.output_bindings.size() && s < scan_out_specs.size(); ++s) {
                if (PackBindingKey(scan_node.output_bindings[s]) != entry.probe_binding_key ||
                    scan_out_specs[s].is_varchar || scan_out_specs[s].is_row_id ||
                    scan_out_specs[s].dtype != entry.key_dtype) continue;
                std::vector<StoreColSpec> one_spec(1u, scan_out_specs[s]);
                if (!EnsureStoreBaseColumnRefs(state, src, one_spec, resident_refs)) break;
                std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
                    resident_refs.find(scan_out_specs[s].cidx);
                if (rit == resident_refs.end()) break;
                DeviceBuffer direct_bits;
                uint64_t popcnt_surv = 0ULL;
                bool ok = false;
                try {
                    ok = TryEvalBitmaskWithLiveSipOnGpu(
                        state, ftbl, all_preds, rit->second, entry, ExprLoweringSite::WHERE_FILTER,
                        in_bits, direct_bits, popcnt_surv);
                } catch (const OutOfRangeException &) {
                    ok = false;
                } catch (const ConversionException &) {
                    ok = false;
                }
                if (!ok) break;
                FinalizeLiveSipBitmaskSelection(
                    state, src.total_rows, std::move(direct_bits), popcnt_surv, skip_select_nonzero,
                    allow_varchar_lazy_mask, defer_select_nonzero_for_lazy_mask,
                    kLazyVarcharBitmaskMinRows, has_selection_out, d_surv_ids_out, surviving_out,
                    pred_out_or_null, bitmask_out_or_null);
                return true;
            }
        }
        return false;
    };

    if (all_preds.empty()) {
        if (try_live_sip_mode_f0(DeviceTable(), nullptr)) {
            return true;
        }
        has_selection_out = false;
        surviving_out = src.total_rows;
        d_surv_ids_out.Reset();
        return true;
    }

    // Per-RG `.tzdb` ZoneMap pruning before loading any GPU columns: proves empty tables in O(1)
    // and clamps selective scans to ONLY surviving RowGroup row spans (row-IDs or span bitmask)!
    DeviceBuffer d_zm_row_ids;
    DeviceBuffer d_zm_bitmask;
    uint64_t zm_surviving_rows = 0ULL;
    bool has_zm_ids = false;
    bool has_zm_bits = false;
    if (src.tz) {
        RowGroupPruneResult zm_pr;
        if (TryPruneTzdbRowGroupsFromGpuPreds(*src.tz, filter_specs, filter_bindings, all_preds,
                                              zm_pr)) {
            if (zm_pr.pruned_rgs > 0u) {
                AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
            }
            if (zm_pr.surviving.empty()) {
                SetStorageBackend("tzdb");
                SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                has_selection_out = true;
                surviving_out = 0ULL;
                d_surv_ids_out.Reset();
                if (pred_out_or_null != nullptr) {
                    *pred_out_or_null = DeviceColumn();
                }
                return true;
            }
            if (zm_pr.pruned_rgs > 0u && zm_pr.surviving_rows > 0ULL &&
                src.total_rows >= 262144ULL &&
                src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                std::vector<std::pair<uint64_t, uint64_t>> spans;
                spans.reserve(zm_pr.surviving.size());
                for (size_t i = 0u; i < zm_pr.surviving.size(); ++i) {
                    const uint64_t rs = zm_pr.surviving[i].row_start;
                    const uint64_t rc = static_cast<uint64_t>(zm_pr.surviving[i].row_count);
                    if (!spans.empty() && spans.back().first + spans.back().second == rs) {
                        spans.back().second += rc;
                    } else {
                        spans.push_back(std::make_pair(rs, rc));
                    }
                }
                const bool compact_span_eligible =
                    (!spans.empty() && spans.size() <= 4u &&
                     zm_pr.surviving_rows * 4ULL < src.total_rows * 3ULL);
                const bool multi_span_ids_eligible =
                    (spans.size() > 4u && zm_pr.surviving_rows * 4ULL < src.total_rows &&
                     zm_pr.surviving_rows <= 16000000ULL);
                if (spans.size() == 1u &&
                    (zm_pr.surviving_rows * 2ULL < src.total_rows ||
                     zm_pr.surviving_rows <= 16000000ULL)) {
                    d_zm_row_ids = MakeArangeI32OnGpu(static_cast<int64_t>(spans[0].first),
                                                      spans[0].second, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    zm_surviving_rows = spans[0].second;
                    has_zm_ids = true;
                } else if ((compact_span_eligible && zm_pr.surviving_rows <= 16000000ULL) ||
                           multi_span_ids_eligible) {
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    if (papi.fill_spans_u32 != nullptr &&
                        spans.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                        std::vector<uint32_t> h_starts(spans.size());
                        std::vector<uint32_t> h_offs(spans.size());
                        std::vector<uint32_t> h_lens(spans.size());
                        uint64_t running = 0ULL;
                        for (size_t s = 0u; s < spans.size(); ++s) {
                            h_starts[s] = static_cast<uint32_t>(spans[s].first);
                            h_offs[s] = static_cast<uint32_t>(running);
                            h_lens[s] = static_cast<uint32_t>(spans[s].second);
                            running += spans[s].second;
                        }
                        if (running > 0ULL) {
                            d_zm_row_ids.Allocate(running * sizeof(uint32_t), state.device_id);
                            CheckPrimStatus(
                                papi.fill_spans_u32(&h_starts[0], &h_offs[0], &h_lens[0],
                                                    static_cast<uint32_t>(spans.size()), running,
                                                    d_zm_row_ids.As<uint32_t>(), state.device_id),
                                "TryEvalStoreScanFiltersToSelection:fill_spans_u32");
                            state.RecordKernelLaunch(1ULL);
                            zm_surviving_rows = running;
                            has_zm_ids = true;
                        }
                    } else {
                        std::vector<uint32_t> h_zm_ids;
                        h_zm_ids.reserve(static_cast<size_t>(zm_pr.surviving_rows));
                        for (size_t s = 0u; s < spans.size(); ++s) {
                            const uint32_t start_u32 = static_cast<uint32_t>(spans[s].first);
                            const uint32_t len_u32 = static_cast<uint32_t>(spans[s].second);
                            for (uint32_t k = 0u; k < len_u32; ++k) {
                                h_zm_ids.push_back(start_u32 + k);
                            }
                        }
                        if (!h_zm_ids.empty()) {
                            d_zm_row_ids.Allocate(
                                static_cast<uint64_t>(h_zm_ids.size()) * sizeof(uint32_t),
                                state.device_id);
                            d_zm_row_ids.CopyFromHost(
                                &h_zm_ids[0],
                                static_cast<uint64_t>(h_zm_ids.size()) * sizeof(uint32_t));
                            zm_surviving_rows = static_cast<uint64_t>(h_zm_ids.size());
                            has_zm_ids = true;
                        }
                    }
                } else if (compact_span_eligible) {
                    d_zm_bitmask = pruner_helpers::BuildCompactSpanBitmaskOnGpu(
                        spans, src.total_rows, state.device_id);
                    zm_surviving_rows = zm_pr.surviving_rows;
                    has_zm_bits = !d_zm_bitmask.Empty();
                }
            }
        }
    }

    // Staged cold-column filter avoidance: evaluate resident or lightweight fixed filter
    // predicates first so zero or compact selective surviving sets never upload 100M-row cold
    // VARCHAR columns or cold secondary fixed columns that would trigger LRU VRAM eviction.
    if (state.forced_variant.empty() && src.total_rows >= 100000ULL &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
        std::vector<uint8_t> is_deferred_cold(filter_specs.size(), 0u);
        std::vector<StoreColSpec> stage1_fspecs;
        bool has_deferred_cold_filter = false;
        bool any_resident_filter = false;
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (filter_slot_used[i] == 0u) {
                continue;
            }
            bool is_res = (resident_refs.find(filter_specs[i].cidx) != resident_refs.end());
            if (!is_res && src.store) {
                const TenzzaColKey key{
                    src.table_hash, src.total_rows, filter_specs[i].cidx, 0u};
                TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
                is_res = MapStoreLayoutToStorageKind(src.store->has_col(key),
                                                     filter_specs[i].is_varchar, sk);
            }
            if (is_res) {
                any_resident_filter = true;
                stage1_fspecs.push_back(filter_specs[i]);
            } else if (filter_specs[i].is_varchar) {
                is_deferred_cold[i] = 1u;
                has_deferred_cold_filter = true;
            } else {
                const uint64_t est_b =
                    src.tz ? EstimateTzdbFullColGpuBytes(*src.tz, filter_specs[i]) : 0ULL;
                const bool high_vram_pressure =
                    (src.tz &&
                     (IsVramTightForColdCol(cur_resident, est_b, budget_bytes) ||
                      (budget_bytes > 0ULL && cur_resident >= (budget_bytes * 3ULL) / 4ULL)));
                if (high_vram_pressure) {
                    is_deferred_cold[i] = 1u;
                    has_deferred_cold_filter = true;
                } else {
                    stage1_fspecs.push_back(filter_specs[i]);
                }
            }
        }

        if (has_deferred_cold_filter && !stage1_fspecs.empty() &&
            (!skip_select_nonzero || any_resident_filter)) {
            std::unordered_map<uint64_t, size_t> fbind_to_slot;
            fbind_to_slot.reserve(filter_bindings.size());
            for (size_t i = 0u; i < filter_bindings.size() && i < filter_specs.size(); ++i) {
                fbind_to_slot[PackBindingKey(filter_bindings[i])] = i;
            }
            std::vector<const Expression *> flat_all;
            flat_all.reserve(all_preds.size());
            for (size_t i = 0u; i < all_preds.size(); ++i) {
                if (all_preds[i]) {
                    FlattenAndExprsForPrune(*all_preds[i], flat_all);
                }
            }
            vector<unique_ptr<Expression>> stage1_preds;
            vector<unique_ptr<Expression>> stage2_rem_preds;
            bool split_safe = true;
            for (size_t i = 0u; i < flat_all.size(); ++i) {
                const Expression *pe = flat_all[i];
                if (!pe || pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) {
                    split_safe = false;
                    break;
                }
                std::unordered_set<uint64_t> pbinds;
                std::unordered_set<idx_t> prefs;
                bool bad = false;
                if (!CollectExprRefsRecursive(*pe, pbinds, prefs, bad) || bad) {
                    split_safe = false;
                    break;
                }
                bool touches_deferred = false;
                for (std::unordered_set<uint64_t>::const_iterator it = pbinds.begin();
                     it != pbinds.end(); ++it) {
                    std::unordered_map<uint64_t, size_t>::const_iterator sit =
                        fbind_to_slot.find(*it);
                    if (sit == fbind_to_slot.end()) {
                        split_safe = false;
                        break;
                    }
                    if (is_deferred_cold[sit->second] != 0u) {
                        touches_deferred = true;
                    }
                }
                for (std::unordered_set<idx_t>::const_iterator it = prefs.begin();
                     split_safe && it != prefs.end(); ++it) {
                    if (*it >= filter_specs.size()) {
                        split_safe = false;
                        break;
                    }
                    if (is_deferred_cold[*it] != 0u) {
                        touches_deferred = true;
                    }
                }
                if (!split_safe) {
                    break;
                }
                if (touches_deferred) {
                    stage2_rem_preds.push_back(pe->Copy());
                } else {
                    stage1_preds.push_back(pe->Copy());
                }
            }

            if (split_safe && !stage1_preds.empty() && !stage2_rem_preds.empty()) {
                for (size_t i = 0u; i < all_preds.size(); ++i) {
                    if (all_preds[i]) {
                        CheckNonBinaryCollationOrThrow(*all_preds[i]);
                    }
                }
                if (!EnsureStoreBaseColumnRefs(state, src, stage1_fspecs, resident_refs)) {
                    return false;
                }
                DeviceTable stage1_tbl;
                stage1_tbl.row_count = src.total_rows;
                stage1_tbl.device_id = state.device_id;
                stage1_tbl.bindings = filter_bindings;
                stage1_tbl.columns.resize(filter_specs.size());
                for (size_t i = 0u; i < filter_specs.size(); ++i) {
                    if (filter_slot_used[i] != 0u && is_deferred_cold[i] == 0u) {
                        std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
                            resident_refs.find(filter_specs[i].cidx);
                        if (rit == resident_refs.end()) {
                            return false;
                        }
                        DeviceColumn c = ShareColumn(rit->second);
                        c.logical_type = filter_specs[i].logical_type;
                        stage1_tbl.columns[i] = std::move(c);
                    } else {
                        stage1_tbl.columns[i].logical_type = filter_specs[i].logical_type;
                        stage1_tbl.columns[i].dtype = filter_specs[i].dtype;
                        stage1_tbl.columns[i].row_count = src.total_rows;
                        stage1_tbl.columns[i].device_id = state.device_id;
                    }
                }

                DeviceBuffer d_stage1_ids;
                uint64_t stage1_surv = 0ULL;
                bool got_stage1_ids = TryEvaluateConjunctionToRowIdsOnGpu(
                    state, stage1_tbl, stage1_preds, ExprLoweringSite::WHERE_FILTER,
                    has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows, d_stage1_ids,
                    stage1_surv);
                if (!got_stage1_ids) {
                    DeviceColumn fpred = EvaluateConjunctionOnGpu(
                        state, stage1_tbl, stage1_preds, ExprLoweringSite::WHERE_FILTER);
                    if (fpred.IsStoreRef()) {
                        EnsureFlatOnGpu(fpred, state.device_id);
                    }
                    d_stage1_ids.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    CheckPrimStatus(
                        papi.select_nonzero(
                            fpred.data.As<uint8_t>(),
                            fpred.has_nulls ? fpred.valid_bits.As<uint64_t>() : nullptr,
                            src.total_rows, d_stage1_ids.As<uint32_t>(), &stage1_surv,
                            state.device_id),
                        "StoreScanStagedFilter:select_nonzero");
                    state.RecordKernelLaunch(1ULL);
                }

                if (stage1_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    if (pred_out_or_null != nullptr) {
                        *pred_out_or_null = DeviceColumn();
                    }
                    return true;
                }

                bool use_selective_stage2 = false;
                if (src.tz) {
                    const uint64_t post_stage1_res = GetStoreResidentBytesSafe(src);
                    for (size_t i = 0u; i < filter_specs.size(); ++i) {
                        if (is_deferred_cold[i] != 0u) {
                            uint64_t est_b = 0ULL;
                            if (ShouldSelectiveFetchColdTzdbCol(src, filter_specs[i], stage1_surv,
                                                                post_stage1_res, budget_bytes,
                                                                est_b)) {
                                use_selective_stage2 = true;
                                break;
                            }
                        }
                    }
                }

                if (use_selective_stage2) {
                    std::vector<DeviceColumn> sub_filter_cols;
                    if (MaterializeSelectedStoreColsOnGpu(state, src, filter_specs,
                                                          d_stage1_ids.As<int32_t>(), stage1_surv,
                                                          resident_refs, sub_filter_cols,
                                                          &d_stage1_ids)) {
                        DeviceTable sub_tbl;
                        sub_tbl.row_count = stage1_surv;
                        sub_tbl.device_id = state.device_id;
                        sub_tbl.bindings = filter_bindings;
                        sub_tbl.columns = std::move(sub_filter_cols);
                        DeviceColumn vpred = EvaluateConjunctionOnGpu(
                            state, sub_tbl, stage2_rem_preds, ExprLoweringSite::WHERE_FILTER);
                        if (vpred.IsStoreRef()) {
                            EnsureFlatOnGpu(vpred, state.device_id);
                        }
                        if (vpred.dtype != TENZZA_DTYPE_BOOL) {
                            vpred = CastColumnOnGpu(state, vpred, LogicalType::BOOLEAN);
                        }
                        DeviceBuffer d_sub_ids(stage1_surv * sizeof(uint32_t), state.device_id);
                        uint64_t final_surv = 0ULL;
                        const PrimitivesApiTable &papi = GetPrimitivesApi();
                        CheckPrimStatus(
                            papi.select_nonzero(
                                vpred.data.As<uint8_t>(),
                                vpred.has_nulls ? vpred.valid_bits.As<uint64_t>() : nullptr,
                                stage1_surv, d_sub_ids.As<uint32_t>(), &final_surv,
                                state.device_id),
                            "StoreScanStagedRem:select_nonzero");
                        state.RecordKernelLaunch(1ULL);
                        has_selection_out = true;
                        surviving_out = final_surv;
                        if (final_surv == 0ULL) {
                            d_surv_ids_out.Reset();
                        } else if (final_surv == stage1_surv) {
                            d_surv_ids_out = std::move(d_stage1_ids);
                        } else {
                            d_surv_ids_out.Allocate(final_surv * sizeof(uint32_t),
                                                    state.device_id);
                            TenzzaColumnView src_ids_v;
                            std::memset(&src_ids_v, 0, sizeof(src_ids_v));
                            src_ids_v.d_data = d_stage1_ids.Data();
                            src_ids_v.row_count = stage1_surv;
                            src_ids_v.dtype = TENZZA_DTYPE_U32;
                            src_ids_v.storage_kind = TENZZA_STORAGE_FLAT;
                            TenzzaColumnView dst_ids_v;
                            std::memset(&dst_ids_v, 0, sizeof(dst_ids_v));
                            dst_ids_v.d_data = d_surv_ids_out.Data();
                            dst_ids_v.row_count = final_surv;
                            dst_ids_v.dtype = TENZZA_DTYPE_U32;
                            dst_ids_v.storage_kind = TENZZA_STORAGE_FLAT;
                            CheckPrimStatus(papi.gather(&src_ids_v, d_sub_ids.As<int32_t>(),
                                                       final_surv, 0u, &dst_ids_v,
                                                       state.device_id),
                                           "StoreScanStagedRem:map_ids");
                            state.RecordKernelLaunch(1ULL);
                        }
                        if (pred_out_or_null != nullptr) {
                            *pred_out_or_null = DeviceColumn();
                        }
                        return true;
                    }
                }

                // Stage-1 predicates already narrowed the scan: carry d_stage1_ids forward so we
                // never re-evaluate stage-1 predicates when finishing stage-2 predicates below.
                if (stage1_surv * 2ULL < src.total_rows) {
                    d_zm_row_ids = std::move(d_stage1_ids);
                    zm_surviving_rows = stage1_surv;
                    has_zm_ids = true;
                    all_preds = std::move(stage2_rem_preds);
                }
            }
        }
    }

    // Load ONLY active filter columns into GpuColumnStore (non-filter & pruned columns untouched!).
    std::vector<StoreColSpec> active_filter_specs;
    active_filter_specs.reserve(filter_specs.size());
    for (size_t i = 0u; i < filter_specs.size(); ++i) {
        if (filter_slot_used[i] != 0u) {
            active_filter_specs.push_back(filter_specs[i]);
        }
    }
    if (!EnsureStoreBaseColumnRefs(state, src, active_filter_specs, resident_refs)) {
        return false;
    }

    DeviceTable filter_table;
    filter_table.row_count = src.total_rows;
    filter_table.device_id = state.device_id;
    filter_table.bindings = filter_bindings;
    filter_table.columns.resize(filter_specs.size());
    for (size_t i = 0; i < filter_specs.size(); ++i) {
        if (filter_slot_used[i] == 0u) {
            filter_table.columns[i].logical_type = filter_specs[i].logical_type;
            filter_table.columns[i].dtype = filter_specs[i].dtype;
            filter_table.columns[i].row_count = src.total_rows;
            filter_table.columns[i].device_id = state.device_id;
            continue;
        }
        std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
            resident_refs.find(filter_specs[i].cidx);
        if (rit == resident_refs.end()) {
            return false;
        }
        DeviceColumn c = ShareColumn(rit->second);
        c.logical_type = filter_specs[i].logical_type;
        filter_table.columns[i] = std::move(c);
    }

    // Mixed fixed + compressed VARCHAR conjunction: evaluate fixed predicates first so when the
    // surviving fixed subset exceeds `kDirectVarcharPredMinFixedRows`, compressed VARCHAR
    // predicates run directly over resident store-refs (zero string decompression/copy) and are
    // intersected against the compact fixed row-ID list via a 1-byte/row boolean gather.
    auto emit_direct_row_ids = [&](DeviceBuffer &&ids_buf, uint64_t direct_surv) -> bool {
        if (direct_surv == 0ULL) {
            has_selection_out = true;
            surviving_out = 0ULL;
            d_surv_ids_out.Reset();
            if (pred_out_or_null != nullptr) {
                *pred_out_or_null = DeviceColumn();
            }
            return true;
        }
        if (direct_surv == src.total_rows) {
            has_selection_out = false;
            surviving_out = src.total_rows;
            d_surv_ids_out.Reset();
            if (pred_out_or_null != nullptr) {
                *pred_out_or_null = MakeConstantColumnOnGpu(
                    Value::BOOLEAN(true), LogicalType::BOOLEAN, src.total_rows, state.device_id);
            }
            return true;
        }
        has_selection_out = true;
        surviving_out = direct_surv;
        d_surv_ids_out = std::move(ids_buf);
        if (pred_out_or_null != nullptr) {
            if (direct_surv > src.total_rows / 4ULL ||
                (allow_varchar_lazy_mask && direct_surv > kMaxDirectRowIdsCompactVarcharRows)) {
                DeviceColumn all_true = MakeConstantColumnOnGpu(
                    Value::BOOLEAN(true), LogicalType::BOOLEAN, direct_surv, state.device_id);
                DeviceColumn scattered;
                if (TryScatterBoolMaskOnGpu(all_true, d_surv_ids_out.As<uint32_t>(), direct_surv,
                                            src.total_rows, state.device_id, scattered)) {
                    state.RecordKernelLaunch(1ULL);
                    *pred_out_or_null = std::move(scattered);
                } else {
                    *pred_out_or_null = DeviceColumn();
                }
            } else {
                *pred_out_or_null = DeviceColumn();
            }
        }
        return true;
    };

    if (!has_zm_ids && try_live_sip_mode_f0(filter_table, has_zm_bits ? &d_zm_bitmask : nullptr)) {
        return true;
    }

    // Encoding-aware 6-tier GPU hardware cost-ordered staged conjunction evaluation across fixed,
    // VARCHAR, and mixed predicates with SQL error-safety, exact bitmask popcount, and selective
    // subset short-circuiting.
    {
        std::vector<uint64_t> col_est_bytes(filter_specs.size(), 0ULL);
        std::vector<uint8_t> col_enc_hints(filter_specs.size(), STORE_FENC_UNKNOWN);
        for (size_t i = 0u; i < filter_specs.size(); ++i) {
            if (src.tz) {
                col_est_bytes[i] = EstimateTzdbFullColGpuBytes(*src.tz, filter_specs[i]);
                col_enc_hints[i] = ClassifyTzdbFilterColEncoding(*src.tz, filter_specs[i]);
            } else if (filter_specs[i].is_varchar) {
                col_est_bytes[i] = 1073741824ULL;
            } else {
                col_est_bytes[i] = src.total_rows * DTypeElementBytes(filter_specs[i].dtype);
            }
        }
        ScopedStoreFilterEncHints enc_hints_guard(&col_enc_hints);
        const bool skip_final_pop = (skip_select_nonzero && bitmask_out_or_null != nullptr);
        CostOrderedConjResult co = TryEvalCostOrderedConjunctionOnGpu(
            state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER, col_est_bytes,
            has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows,
            has_zm_bits ? &d_zm_bitmask : nullptr, has_zm_bits,
            has_zm_bits ? zm_surviving_rows : 0ULL, nullptr, skip_final_pop);
        if (co.handled) {
            if (co.is_row_ids) {
                return emit_direct_row_ids(std::move(co.d_row_ids), co.surviving);
            }
            if (co.has_surviving && co.surviving == 0ULL) {
                return emit_direct_row_ids(DeviceBuffer(), 0ULL);
            }
            if (co.has_surviving && co.surviving == src.total_rows) {
                has_selection_out = false;
                surviving_out = src.total_rows;
                d_surv_ids_out.Reset();
                return true;
            }
            if (skip_select_nonzero && bitmask_out_or_null != nullptr) {
                has_selection_out = true;
                surviving_out = co.has_surviving ? co.surviving : src.total_rows;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(co.bitmask);
                return true;
            }
            if (skip_select_nonzero && pred_out_or_null != nullptr &&
                bitmask_out_or_null == nullptr && co.has_surviving) {
                has_selection_out = true;
                surviving_out = co.surviving;
                d_surv_ids_out.Reset();
                *pred_out_or_null = DeviceColumn();
                return true;
            }
            if (defer_select_nonzero_for_lazy_mask && bitmask_out_or_null != nullptr &&
                co.has_surviving &&
                (co.surviving > src.total_rows / 16ULL ||
                 (allow_varchar_lazy_mask && co.surviving > kLazyVarcharBitmaskMinRows))) {
                has_selection_out = true;
                surviving_out = co.surviving;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(co.bitmask);
                return true;
            }
            const uint64_t alloc_rows =
                (co.has_surviving && co.surviving <= src.total_rows)
                    ? std::max<uint64_t>(1ULL, co.surviving)
                    : src.total_rows;
            d_surv_ids_out.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
            uint64_t final_surv = 0ULL;
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.select_nonzero(nullptr, co.bitmask.As<uint64_t>(), src.total_rows,
                                               d_surv_ids_out.As<uint32_t>(), &final_surv,
                                               state.device_id),
                           "StoreScanCostOrdered:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            has_selection_out = (final_surv < src.total_rows);
            surviving_out = final_surv;
            if (bitmask_out_or_null != nullptr) {
                *bitmask_out_or_null = std::move(co.bitmask);
            }
            return true;
        }
    }

    // Direct selectivity-ordered conjunction -> compacted surviving row IDs (skips 100 MB BOOL
    // scatter and redundant 100M-row select_nonzero on selective multi-predicate / ZoneMap scans).
    {
        DeviceBuffer d_direct_ids;
        uint64_t direct_surv = 0ULL;
        if (TryEvaluateConjunctionToRowIdsOnGpu(
                state, filter_table, all_preds, ExprLoweringSite::WHERE_FILTER,
                has_zm_ids ? &d_zm_row_ids : nullptr, zm_surviving_rows, d_direct_ids,
                direct_surv)) {
            return emit_direct_row_ids(std::move(d_direct_ids), direct_surv);
        }
    }

    // Single-predicate empty-string comparison on a resident VARCHAR_NATIVE_REF column:
    // evaluate directly to a packed 1-bit/row filter bitmask via S1 Mode A (zero BOOL alloc).
    if (bitmask_out_or_null != nullptr || pred_out_or_null == nullptr) {
        DeviceBuffer direct_bits;
        if (TryEvalSingleVNativeEmptyPredListToBitmask(state, filter_table, all_preds,
                                                       direct_bits) ||
            (!has_zm_ids && !has_zm_bits &&
             ops_detail::TryEvalDirect2ColVarcharCmpBitmaskOnGpu(state, filter_table, all_preds,
                                                                 direct_bits))) {
            if (skip_select_nonzero && bitmask_out_or_null != nullptr) {
                has_selection_out = true;
                surviving_out = src.total_rows;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(direct_bits);
                return true;
            }
            if (defer_select_nonzero_for_lazy_mask && src.total_rows >= 262144ULL &&
                bitmask_out_or_null != nullptr) {
                uint64_t popcnt_surv = 0ULL;
                if (TryCountBitmaskSetBitsOnGpu(state, direct_bits, src.total_rows, popcnt_surv)) {
                    if (popcnt_surv == 0ULL) {
                        has_selection_out = true;
                        surviving_out = 0ULL;
                        d_surv_ids_out.Reset();
                        if (pred_out_or_null != nullptr) {
                            *pred_out_or_null = DeviceColumn();
                        }
                        return true;
                    }
                    if (popcnt_surv == src.total_rows) {
                        has_selection_out = false;
                        surviving_out = src.total_rows;
                        d_surv_ids_out.Reset();
                        return true;
                    }
                    if (popcnt_surv > src.total_rows / 16ULL ||
                        (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows)) {
                        has_selection_out = true;
                        surviving_out = popcnt_surv;
                        d_surv_ids_out.Reset();
                        *bitmask_out_or_null = std::move(direct_bits);
                        return true;
                    }
                    d_surv_ids_out.Allocate(popcnt_surv * sizeof(uint32_t), state.device_id);
                    uint64_t surviving = 0ULL;
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    CheckPrimStatus(papi.select_nonzero(nullptr, direct_bits.As<uint64_t>(),
                                                       src.total_rows,
                                                       d_surv_ids_out.As<uint32_t>(), &surviving,
                                                       state.device_id),
                                   "StoreScanDirectEmptyBits:select_nonzero_packed");
                    state.RecordKernelLaunch(1ULL);
                    surviving_out = surviving;
                    has_selection_out = (surviving < src.total_rows);
                    *bitmask_out_or_null = std::move(direct_bits);
                    return true;
                }
            }
            d_surv_ids_out.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
            uint64_t surviving = 0ULL;
            const PrimitivesApiTable &papi = GetPrimitivesApi();
            CheckPrimStatus(papi.select_nonzero(nullptr, direct_bits.As<uint64_t>(), src.total_rows,
                                               d_surv_ids_out.As<uint32_t>(), &surviving,
                                               state.device_id),
                           "StoreScanDirectEmptyBits:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            surviving_out = surviving;
            has_selection_out = (surviving < src.total_rows);
            if (surviving == 0ULL) {
                d_surv_ids_out.Reset();
            }
            if (bitmask_out_or_null != nullptr) {
                *bitmask_out_or_null = std::move(direct_bits);
            }
            return true;
        }
    }

    // Mode F0 E5 direct-to-bitmask fast path for pure fixed-width safe predicates on medium tables
    // (32K..131K rows) or single-predicate scans that bypassed staged conjunction: produces a
    // packed 1-bit/row bitmask directly without allocating a BOOL column or eager compaction.
    if (state.forced_variant.empty() && !has_zm_ids && !has_zm_bits &&
        src.total_rows >= 32768ULL &&
        (bitmask_out_or_null != nullptr || pred_out_or_null == nullptr)) {
        std::vector<const Expression *> safe_fixed_preds;
        safe_fixed_preds.reserve(all_preds.size());
        bool all_safe_fixed = !all_preds.empty();
        for (size_t i = 0u; i < all_preds.size(); ++i) {
            if (!all_preds[i] || all_preds[i]->CanThrow() ||
                ExprContainsErrorFunction(*all_preds[i]) ||
                !pruner_helpers::IsSafeDirectBitmaskFixedExpr(*all_preds[i])) {
                all_safe_fixed = false;
                break;
            }
            safe_fixed_preds.push_back(all_preds[i].get());
        }
        DeviceBuffer direct_bits;
        bool fixed_direct_ok = false;
        if (all_safe_fixed) {
            try {
                fixed_direct_ok = pruner_helpers::TryEvalFixedPredsDirectToBitmaskOnGpu(
                    state, filter_table, safe_fixed_preds, ExprLoweringSite::WHERE_FILTER,
                    direct_bits);
            } catch (const OutOfRangeException &) {
                fixed_direct_ok = false;
            } catch (const ConversionException &) {
                fixed_direct_ok = false;
            }
        }
        if (fixed_direct_ok) {
            if (skip_select_nonzero && bitmask_out_or_null != nullptr) {
                has_selection_out = true;
                surviving_out = src.total_rows;
                d_surv_ids_out.Reset();
                *bitmask_out_or_null = std::move(direct_bits);
                return true;
            }
            uint64_t popcnt_surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, direct_bits, src.total_rows, popcnt_surv)) {
                if (popcnt_surv == 0ULL) {
                    return emit_direct_row_ids(DeviceBuffer(), 0ULL);
                }
                if (popcnt_surv == src.total_rows) {
                    has_selection_out = false;
                    surviving_out = src.total_rows;
                    d_surv_ids_out.Reset();
                    return true;
                }
                if (defer_select_nonzero_for_lazy_mask && bitmask_out_or_null != nullptr &&
                    (popcnt_surv > src.total_rows / 16ULL ||
                     (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows))) {
                    has_selection_out = true;
                    surviving_out = popcnt_surv;
                    d_surv_ids_out.Reset();
                    *bitmask_out_or_null = std::move(direct_bits);
                    return true;
                }
                d_surv_ids_out.Allocate(std::max<uint64_t>(1ULL, popcnt_surv) * sizeof(uint32_t),
                                        state.device_id);
                uint64_t final_surv = 0ULL;
                const PrimitivesApiTable &papi = GetPrimitivesApi();
                CheckPrimStatus(papi.select_nonzero(nullptr, direct_bits.As<uint64_t>(),
                                                   src.total_rows, d_surv_ids_out.As<uint32_t>(),
                                                   &final_surv, state.device_id),
                               "StoreScanDirectFixedBits:select_nonzero");
                state.RecordKernelLaunch(1ULL);
                has_selection_out = (final_surv < src.total_rows);
                surviving_out = final_surv;
                if (bitmask_out_or_null != nullptr) {
                    *bitmask_out_or_null = std::move(direct_bits);
                }
                return true;
            }
        }
    }

    // Evaluate predicates on GPU (VARCHAR LIKE/CONTAINS/EQ runs directly on VARCHAR_NATIVE_REF via S1!).
    DeviceColumn pred = EvaluateConjunctionOnGpu(state, filter_table, all_preds,
                                                    ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) {
        EnsureFlatOnGpu(pred, state.device_id);
    }

    if (skip_select_nonzero && pred_out_or_null != nullptr) {
        has_selection_out = true;
        surviving_out = src.total_rows;
        *pred_out_or_null = std::move(pred);
        return true;
    }

    if (defer_select_nonzero_for_lazy_mask && src.total_rows >= 262144ULL &&
        (bitmask_out_or_null != nullptr || pred_out_or_null != nullptr)) {
        if (bitmask_out_or_null != nullptr) {
            DeviceBuffer packed_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id);
            state.RecordKernelLaunch(1ULL);
            uint64_t popcnt_surv = 0ULL;
            if (TryCountBitmaskSetBitsOnGpu(state, packed_bits, src.total_rows, popcnt_surv)) {
                if (popcnt_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    if (pred_out_or_null != nullptr) {
                        *pred_out_or_null = DeviceColumn();
                    }
                    return true;
                }
                if (popcnt_surv == src.total_rows) {
                    has_selection_out = false;
                    surviving_out = src.total_rows;
                    d_surv_ids_out.Reset();
                    return true;
                }
                if (popcnt_surv > src.total_rows / 16ULL ||
                    (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows)) {
                    has_selection_out = true;
                    surviving_out = popcnt_surv;
                    d_surv_ids_out.Reset();
                    *bitmask_out_or_null = std::move(packed_bits);
                    return true;
                }
                d_surv_ids_out.Allocate(popcnt_surv * sizeof(uint32_t), state.device_id);
                uint64_t surviving = 0ULL;
                const PrimitivesApiTable &papi = GetPrimitivesApi();
                CheckPrimStatus(papi.select_nonzero(nullptr, packed_bits.As<uint64_t>(),
                                                   src.total_rows, d_surv_ids_out.As<uint32_t>(),
                                                   &surviving, state.device_id),
                               "StoreScanLateMat:select_nonzero_packed");
                state.RecordKernelLaunch(1ULL);
                surviving_out = surviving;
                has_selection_out = (surviving < src.total_rows);
                *bitmask_out_or_null = std::move(packed_bits);
                return true;
            }
            *bitmask_out_or_null = std::move(packed_bits);
        } else if (pred_out_or_null != nullptr) {
            uint64_t popcnt_surv = 0ULL;
            if (TryCountBoolTrueOnGpu(state, pred, popcnt_surv)) {
                if (popcnt_surv == 0ULL) {
                    has_selection_out = true;
                    surviving_out = 0ULL;
                    d_surv_ids_out.Reset();
                    *pred_out_or_null = DeviceColumn();
                    return true;
                }
                if (popcnt_surv == src.total_rows) {
                    has_selection_out = false;
                    surviving_out = src.total_rows;
                    d_surv_ids_out.Reset();
                    *pred_out_or_null = std::move(pred);
                    return true;
                }
                if (popcnt_surv > src.total_rows / 16ULL ||
                    (allow_varchar_lazy_mask && popcnt_surv > kLazyVarcharBitmaskMinRows)) {
                    has_selection_out = true;
                    surviving_out = popcnt_surv;
                    d_surv_ids_out.Reset();
                    *pred_out_or_null = std::move(pred);
                    return true;
                }
            }
        }
    }

    d_surv_ids_out.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
    uint64_t surviving = 0ULL;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    CheckPrimStatus(
        papi.select_nonzero(pred.data.As<uint8_t>(),
                            pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                            src.total_rows, d_surv_ids_out.As<uint32_t>(), &surviving,
                            state.device_id),
        "StoreScanLateMat:select_nonzero");
    state.RecordKernelLaunch(1ULL);

    surviving_out = surviving;
    // If all rows survived in-order, keep selection unset so downstream gets zero-copy store refs!
    has_selection_out = (surviving < src.total_rows);
    if (pred_out_or_null != nullptr) {
        *pred_out_or_null = std::move(pred);
    }
    return true;
}

// Unified Zero-Copy GpuColumnStore Scan + Late-Materialization Filter entrypoint.
bool TryExecuteStoreScanOrFilter(ExecRuntimeState &state, const ExecNode &scan_node,
                                 const ExecNode *extra_filter_or_null,
                                 DeviceTable &out_table,
                                 bool allow_lazy_varchar_mask) {
    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, scan_node, src)) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, scan_node, scan_out_specs)) {
        return false;
    }

    // Determine final output specs (applying optional FILTER projection_map).
    std::vector<StoreColSpec> final_out_specs;
    const vector<ColumnBinding> &final_bindings =
        extra_filter_or_null ? extra_filter_or_null->output_bindings : scan_node.output_bindings;
    if (extra_filter_or_null && !extra_filter_or_null->projection_map.empty()) {
        final_out_specs.reserve(extra_filter_or_null->projection_map.size());
        for (size_t i = 0; i < extra_filter_or_null->projection_map.size(); ++i) {
            const idx_t src_i = extra_filter_or_null->projection_map[i];
            if (src_i >= scan_out_specs.size()) {
                return false;
            }
            final_out_specs.push_back(scan_out_specs[src_i]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }

    bool any_varchar_out = false;
    bool any_rowid_out = false;
    for (size_t i = 0; i < final_out_specs.size(); ++i) {
        if (final_out_specs[i].is_varchar) {
            any_varchar_out = true;
        }
        if (final_out_specs[i].is_row_id) {
            any_rowid_out = true;
        }
    }

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    DeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, scan_node, extra_filter_or_null, scan_out_specs, resident_refs, has_sel,
            d_surv_ids, surviving, any_rowid_out ? nullptr : &pred_col, false,
            allow_lazy_varchar_mask && any_varchar_out, !any_rowid_out,
            any_rowid_out ? nullptr : &direct_bitmask)) {
        return false;
    }

    if (has_sel && surviving == 0ULL) {
        const vector<LogicalType> &final_types =
            extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
        out_table = MakeEmptyTableFromSchema(final_types, final_bindings, state.device_id);
        return true;
    }

    // High-selectivity filter or large surviving VARCHAR store-ref set: keep zero-copy compressed
    // store-ref columns attached to a packed 1-bit/row filter bitmask rather than eagerly unpacking
    // potentially >4 GiB of flat VARCHAR bytes, EXCEPT when selective `.tzdb` fetch is preferred
    // to avoid uploading cold secondary columns that would evict hot resident columns.
    bool prefer_selective_cold_out = false;
    if (has_sel && src.tz && surviving > 0ULL && surviving <= 65536ULL &&
        surviving * 20ULL < src.total_rows) {
        const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
        const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
        for (size_t i = 0u; i < final_out_specs.size(); ++i) {
            const StoreColSpec &sp = final_out_specs[i];
            if (sp.is_row_id || resident_refs.find(sp.cidx) != resident_refs.end()) {
                continue;
            }
            const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            if (!src.store ||
                !MapStoreLayoutToStorageKind(src.store->has_col(key), sp.is_varchar, sk)) {
                uint64_t est_b = 0ULL;
                if (ShouldSelectiveFetchColdTzdbCol(src, sp, surviving, cur_resident, budget_bytes,
                                                    est_b)) {
                    prefer_selective_cold_out = true;
                    break;
                }
            }
        }
    }
    const bool has_lazy_mask_source =
        !direct_bitmask.Empty() ||
        (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL) ||
        (!d_surv_ids.Empty() && surviving > 0ULL);
    const bool has_direct_row_ids = !d_surv_ids.Empty();
    const uint64_t varchar_lazy_min =
        has_direct_row_ids ? kMaxDirectRowIdsCompactVarcharRows : kLazyVarcharBitmaskMinRows;
    const bool allow_rowid_lazy =
        (!any_rowid_out) || (any_varchar_out && surviving > varchar_lazy_min);
    const bool keep_lazy_bitmask =
        has_sel && allow_rowid_lazy && !prefer_selective_cold_out && surviving > 0ULL &&
        has_lazy_mask_source &&
        ((src.total_rows > 4096ULL && surviving > src.total_rows / 16ULL) ||
         (allow_lazy_varchar_mask && any_varchar_out && surviving > varchar_lazy_min));

    auto emit_lazy_bitmask_table = [&]() -> bool {
        std::vector<DeviceColumn> out_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr,
                                               src.total_rows, resident_refs, out_cols)) {
            return false;
        }
        DeviceBuffer lazy_bits;
        if (!direct_bitmask.Empty()) {
            lazy_bits = std::move(direct_bitmask);
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL) {
            lazy_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else if (!d_surv_ids.Empty() && surviving > 0ULL) {
            DeviceColumn all_true = MakeConstantColumnOnGpu(
                Value::BOOLEAN(true), LogicalType::BOOLEAN, surviving, state.device_id);
            DeviceColumn scattered;
            if (!TryScatterBoolMaskOnGpu(all_true, d_surv_ids.As<uint32_t>(), surviving,
                                         src.total_rows, state.device_id, scattered)) {
                return false;
            }
            state.RecordKernelLaunch(1ULL);
            lazy_bits = PackBoolColumnToBitmaskOnGpu(scattered, state.device_id);
            state.RecordKernelLaunch(1ULL);
        } else {
            return false;
        }
        out_table = DeviceTable();
        out_table.row_count = src.total_rows;
        out_table.device_id = state.device_id;
        out_table.bindings = final_bindings;
        out_table.columns = std::move(out_cols);
        out_table.filter_bitmask = std::move(lazy_bits);
        out_table.has_filter_bitmask = true;
        out_table.has_filter_surviving_count = true;
        out_table.filter_surviving_count = surviving;
        if (!d_surv_ids.Empty() && d_surv_ids.SizeBytes() <= kMaxCachedFilterRowIdsBytes &&
            surviving * sizeof(uint32_t) <= d_surv_ids.SizeBytes()) {
            out_table.filter_surviving_row_ids = std::move(d_surv_ids);
        }
        return true;
    };

    if (keep_lazy_bitmask) {
        return emit_lazy_bitmask_table();
    }

    if (has_sel && !keep_lazy_bitmask && d_surv_ids.Empty() && surviving > 0ULL) {
        const uint64_t alloc_rows =
            (surviving <= src.total_rows) ? surviving : src.total_rows;
        d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!direct_bitmask.Empty()) {
            CheckPrimStatus(papi.select_nonzero(nullptr, direct_bitmask.As<uint64_t>(),
                                               src.total_rows, d_surv_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "TryExecuteStoreScanOrFilter:select_nonzero_bitmask");
        } else if (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL) {
            CheckPrimStatus(
                papi.select_nonzero(pred_col.data.As<uint8_t>(),
                                    pred_col.has_nulls ? pred_col.valid_bits.As<uint64_t>()
                                                       : nullptr,
                                    src.total_rows, d_surv_ids.As<uint32_t>(), &surviving,
                                    state.device_id),
                "TryExecuteStoreScanOrFilter:select_nonzero_fallback");
        } else {
            return false;
        }
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            const vector<LogicalType> &final_types =
                extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
            out_table = MakeEmptyTableFromSchema(final_types, final_bindings, state.device_id);
            return true;
        }
        has_sel = (surviving < src.total_rows);
    }

    if (has_sel && !keep_lazy_bitmask) {
        const vector<LogicalType> &final_types =
            extra_filter_or_null ? extra_filter_or_null->output_types : scan_node.output_types;
        if (TryMaterializeTinyTzdbRowsToHostTable(
                state, src, final_out_specs, final_types, final_bindings, d_surv_ids.Data(),
                surviving, "TryExecuteStoreScanOrFilter:host_point_row_ids_d2h", out_table)) {
            return true;
        }
    }

    std::vector<DeviceColumn> out_cols;
    try {
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr,
                has_sel ? surviving : src.total_rows, resident_refs, out_cols,
                has_sel ? &d_surv_ids : nullptr)) {
            return false;
        }
    } catch (const OutOfRangeException &) {
        if (has_sel && !any_rowid_out && allow_lazy_varchar_mask && any_varchar_out &&
            surviving > 0ULL && emit_lazy_bitmask_table()) {
            return true;
        }
        throw;
    }

    out_table = DeviceTable();
    out_table.row_count = has_sel ? surviving : src.total_rows;
    out_table.device_id = state.device_id;
    out_table.bindings = final_bindings;
    out_table.columns = std::move(out_cols);
    return true;
}

// Updates `gathered_col.valid_bits` in-place after a conditional `GatherColumn(..., true)`
// with `-1` sentinels for an empty-string (`""`) branch when the source VARCHAR column may
// contain SQL NULLs: `out_valid = gathered_valid | lit_taken_bits`, where `lit_taken_bits` is
// `~cond_bits` when `col_on_then == true` and `cond_bits` when `col_on_then == false`.
void UnionValidBitmaskForCondEmptyStrOnGpu(ExecRuntimeState &state,
                                           DeviceColumn &gathered_col,
                                           const DeviceColumn &cond_col, bool col_on_then) {
    const uint64_t n = gathered_col.row_count;
    if (n == 0ULL || !gathered_col.has_nulls || gathered_col.valid_bits.Empty()) {
        return;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t words = BitmaskWordCount(n);

    DeviceBuffer cond_bits = PackBoolColumnToBitmaskOnGpu(cond_col, state.device_id);
    state.RecordKernelLaunch(1ULL);

    DeviceBuffer lit_bits;
    if (col_on_then) {
        lit_bits.Allocate(words * sizeof(uint64_t), state.device_id);
        TenzzaColumnView v_in;
        std::memset(&v_in, 0, sizeof(v_in));
        v_in.d_valid_bits = cond_bits.As<uint64_t>();
        v_in.row_count = n;
        v_in.dtype = TENZZA_DTYPE_U8;
        v_in.storage_kind = TENZZA_STORAGE_FLAT;
        v_in.has_nulls = 1u;

        TenzzaColumnView v_not;
        std::memset(&v_not, 0, sizeof(v_not));
        v_not.d_valid_bits = lit_bits.As<uint64_t>();
        v_not.row_count = n;
        v_not.dtype = TENZZA_DTYPE_U8;
        v_not.storage_kind = TENZZA_STORAGE_FLAT;
        v_not.has_nulls = 1u;

        CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_NOT, nullptr, &v_in, nullptr,
                                              0LL, 0LL, &v_not, state.device_id),
                       "FusedCondVarcharProj:VALIDITY_NOT");
        state.RecordKernelLaunch(1ULL);
    } else {
        lit_bits = std::move(cond_bits);
    }

    DeviceBuffer out_valid(words * sizeof(uint64_t), state.device_id);
    TenzzaColumnView v_gath;
    std::memset(&v_gath, 0, sizeof(v_gath));
    v_gath.d_valid_bits = gathered_col.valid_bits.As<uint64_t>();
    v_gath.row_count = n;
    v_gath.dtype = TENZZA_DTYPE_U8;
    v_gath.storage_kind = TENZZA_STORAGE_FLAT;
    v_gath.has_nulls = 1u;

    TenzzaColumnView v_lit;
    std::memset(&v_lit, 0, sizeof(v_lit));
    v_lit.d_valid_bits = lit_bits.As<uint64_t>();
    v_lit.row_count = n;
    v_lit.dtype = TENZZA_DTYPE_U8;
    v_lit.storage_kind = TENZZA_STORAGE_FLAT;
    v_lit.has_nulls = 1u;

    TenzzaColumnView v_out;
    std::memset(&v_out, 0, sizeof(v_out));
    v_out.d_valid_bits = out_valid.As<uint64_t>();
    v_out.row_count = n;
    v_out.dtype = TENZZA_DTYPE_U8;
    v_out.storage_kind = TENZZA_STORAGE_FLAT;
    v_out.has_nulls = 1u;

    CheckPrimStatus(papi.elementwise_where(TENZZA_EW_VALIDITY_OR, nullptr, &v_gath, &v_lit, 0LL,
                                          0LL, &v_out, state.device_id),
                   "FusedCondVarcharProj:VALIDITY_OR");
    state.RecordKernelLaunch(1ULL);

    gathered_col.has_nulls = (v_out.has_nulls != 0u);
    if (gathered_col.has_nulls) {
        gathered_col.valid_bits = std::move(out_valid);
    } else {
        gathered_col.valid_bits.Reset();
    }
}

// Single-pass fused projection over `[FILTER]? -> SEQ_SCAN` for conditional zero-literal VARCHAR
// CASE expressions (`CASE WHEN <cond> THEN <str_col> ELSE ''|NULL END` and symmetric forms):
// skips eagerly materializing `<str_col>` across all surviving rows, evaluates `<cond>` on the
// compact surviving subset, and performs ONE conditional `GatherColumn` directly from the
// zero-copy compressed store reference (eliminating inactive string decoding, a duplicate flat
// VARCHAR buffer, and two-pass microtile string copying).
bool TryExecuteFusedStoreScanProjection(ExecRuntimeState &state, const ExecNode &node,
                                        DeviceTable &out_table) {
    if (!state.forced_variant.empty() || node.children.size() != 1u || !node.children[0] ||
        node.expressions.empty() || node.expressions.size() != node.output_bindings.size()) {
        return false;
    }

    const ExecNode *child = node.children[0].get();
    const ExecNode *scan_node = nullptr;
    const ExecNode *extra_filter = nullptr;
    if (child->kind == ExecNodeKind::SEQ_SCAN && child->table_function.function) {
        scan_node = child;
    } else if (child->kind == ExecNodeKind::FILTER && child->children.size() == 1u &&
               child->children[0] && child->children[0]->kind == ExecNodeKind::SEQ_SCAN &&
               child->children[0]->table_function.function) {
        extra_filter = child;
        scan_node = child->children[0].get();
    } else {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }
    std::vector<StoreColSpec> final_out_specs;
    const vector<ColumnBinding> &final_bindings =
        extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        final_out_specs.reserve(extra_filter->projection_map.size());
        for (size_t i = 0u; i < extra_filter->projection_map.size(); ++i) {
            const idx_t src_i = extra_filter->projection_map[i];
            if (src_i >= scan_out_specs.size()) {
                return false;
            }
            final_out_specs.push_back(scan_out_specs[src_i]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }
    if (final_out_specs.size() != final_bindings.size()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> bind_to_slot;
    bind_to_slot.reserve(final_bindings.size());
    for (size_t i = 0u; i < final_bindings.size(); ++i) {
        bind_to_slot[PackBindingKey(final_bindings[i])] = i;
    }

    auto try_zero_lit = [](const Expression *ex, bool &is_null_out) -> bool {
        if (ex == nullptr) {
            is_null_out = true;
            return true;
        }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = ex->Cast<BoundConstantExpression>().value;
            if (v.IsNull()) {
                is_null_out = true;
                return true;
            }
            if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) {
                is_null_out = false;
                return true;
            }
        }
        return false;
    };

    auto try_varchar_slot = [&](const Expression *ex, const LogicalType &expected_type,
                                size_t &slot_out) -> bool {
        if (ex == nullptr) {
            return false;
        }
        const ExpressionClass cls = ex->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bind_to_slot.find(PackBindingKey(cr.binding));
            if (it == bind_to_slot.end() || it->second >= final_out_specs.size()) {
                return false;
            }
            const StoreColSpec &sp = final_out_specs[it->second];
            if (!sp.is_varchar || sp.is_row_id || sp.logical_type != expected_type) {
                return false;
            }
            slot_out = it->second;
            return true;
        }
        if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ex->Cast<BoundReferenceExpression>();
            if (br.index >= final_out_specs.size()) {
                return false;
            }
            const StoreColSpec &sp = final_out_specs[br.index];
            if (!sp.is_varchar || sp.is_row_id || sp.logical_type != expected_type) {
                return false;
            }
            slot_out = static_cast<size_t>(br.index);
            return true;
        }
        return false;
    };

    std::vector<CondZeroLitVarcharCaseSpec> case_specs(node.expressions.size());
    std::vector<uint8_t> direct_needed_slot(final_out_specs.size(), 0u);
    bool any_candidate_case = false;

    auto mark_expr_slots = [&](const Expression &expr) -> bool {
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
            return false;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = bind_to_slot.find(*it);
            if (sit == bind_to_slot.end() || sit->second >= direct_needed_slot.size()) {
                return false;
            }
            direct_needed_slot[sit->second] = 1u;
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it >= direct_needed_slot.size()) {
                return false;
            }
            direct_needed_slot[*it] = 1u;
        }
        return true;
    };

    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i]) {
            return false;
        }
        const Expression &e = *node.expressions[i];
        CheckNonBinaryCollationOrThrow(e);
        if (ExprContainsErrorFunction(e)) {
            return false;
        }
        bool matched = false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_CASE &&
            e.return_type.id() == LogicalTypeId::VARCHAR) {
            const BoundCaseExpression &ce = e.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr &&
                ce.case_checks[0].then_expr && !ce.case_checks[0].when_expr->IsVolatile() &&
                !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vslot = 0u;
                bool lit_null = false;
                if (try_varchar_slot(ce.case_checks[0].then_expr.get(), ce.return_type, vslot) &&
                    try_zero_lit(ce.else_expr.get(), lit_null)) {
                    case_specs[i].active = true;
                    case_specs[i].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[i].src_slot = vslot;
                    case_specs[i].col_on_then = true;
                    case_specs[i].lit_is_null = lit_null;
                    matched = true;
                } else if (try_zero_lit(ce.case_checks[0].then_expr.get(), lit_null) &&
                           try_varchar_slot(ce.else_expr.get(), ce.return_type, vslot)) {
                    case_specs[i].active = true;
                    case_specs[i].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[i].src_slot = vslot;
                    case_specs[i].col_on_then = false;
                    case_specs[i].lit_is_null = lit_null;
                    matched = true;
                }
            }
        }
        if (matched) {
            if (!mark_expr_slots(*case_specs[i].when_expr)) {
                return false;
            }
            any_candidate_case = true;
        } else {
            if (!mark_expr_slots(e)) {
                return false;
            }
        }
    }

    if (!any_candidate_case) {
        return false;
    }

    // Fuse only conditional CASE columns that are NOT also required unmasked by another output.
    bool any_fused_case = false;
    for (size_t i = 0u; i < case_specs.size(); ++i) {
        if (!case_specs[i].active) {
            continue;
        }
        if (direct_needed_slot[case_specs[i].src_slot] != 0u) {
            case_specs[i].active = false;
        } else {
            any_fused_case = true;
        }
    }
    if (!any_fused_case) {
        return false;
    }

    // Step 1: Evaluate scan/filter predicates to compact surviving row IDs (no 400 MB over-alloc).
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving, nullptr,
                                            false, /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/true,
                                            &direct_bitmask)) {
        return false;
    }

    if (has_sel && surviving == 0ULL) {
        out_table =
            MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    }
    if (has_sel && d_surv_ids.Empty() && surviving > 0ULL) {
        if (direct_bitmask.Empty()) {
            return false;
        }
        const uint64_t alloc_rows =
            (surviving <= src.total_rows) ? surviving : src.total_rows;
        d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(nullptr, direct_bitmask.As<uint64_t>(), src.total_rows,
                                           d_surv_ids.As<uint32_t>(), &surviving, state.device_id),
                       "FusedCondVarcharProj:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            out_table =
                MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        has_sel = (surviving < src.total_rows);
    }

    const uint64_t out_rows = has_sel ? surviving : src.total_rows;

    auto finish_standard_with_sel = [&]() -> bool {
        std::vector<DeviceColumn> full_cols;
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
                resident_refs, full_cols, has_sel ? &d_surv_ids : nullptr)) {
            return false;
        }
        DeviceTable full_tbl;
        full_tbl.row_count = out_rows;
        full_tbl.device_id = state.device_id;
        full_tbl.bindings = final_bindings;
        full_tbl.columns = std::move(full_cols);
        out_table = ExecuteProjectionNodeWithInput(state, node, std::move(full_tbl));
        return true;
    };

    // Step 2: Ensure every fused conditional VARCHAR column is a resident compressed store-ref
    // (deferring to selective `.tzdb` fetch with our already-computed `d_surv_ids` if cold & tiny).
    std::vector<StoreColSpec> fused_ensure_specs;
    std::unordered_set<uint32_t> fused_seen_cidx;
    const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
    const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
    for (size_t i = 0u; i < case_specs.size(); ++i) {
        if (!case_specs[i].active) {
            continue;
        }
        const StoreColSpec &sp = final_out_specs[case_specs[i].src_slot];
        if (fused_seen_cidx.find(sp.cidx) != fused_seen_cidx.end()) {
            continue;
        }
        fused_seen_cidx.insert(sp.cidx);
        if (resident_refs.find(sp.cidx) != resident_refs.end()) {
            continue;
        }
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                state.device_id);
        } else {
            uint64_t est_b = 0ULL;
            if (has_sel && src.tz &&
                ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_resident, budget_bytes,
                                                est_b)) {
                return finish_standard_with_sel();
            }
            fused_ensure_specs.push_back(sp);
        }
    }
    if (!fused_ensure_specs.empty() &&
        !EnsureStoreBaseColumnRefs(state, src, fused_ensure_specs, resident_refs)) {
        return finish_standard_with_sel();
    }
    for (size_t i = 0u; i < case_specs.size(); ++i) {
        if (!case_specs[i].active) {
            continue;
        }
        const uint32_t cidx = final_out_specs[case_specs[i].src_slot].cidx;
        std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
            resident_refs.find(cidx);
        if (rit == resident_refs.end() || !rit->second.IsStoreRef() ||
            rit->second.dtype != TENZZA_DTYPE_VARCHAR) {
            return finish_standard_with_sel();
        }
    }

    // Step 3: Materialize ONLY the directly-needed scan columns (skipping fused conditional cols).
    std::vector<StoreColSpec> direct_specs;
    std::vector<size_t> direct_slot_indices;
    direct_specs.reserve(final_out_specs.size());
    direct_slot_indices.reserve(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        if (direct_needed_slot[s] != 0u) {
            direct_specs.push_back(final_out_specs[s]);
            direct_slot_indices.push_back(s);
        }
    }
    std::vector<DeviceColumn> direct_cols;
    if (!MaterializeSelectedStoreColsOnGpu(
            state, src, direct_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
            resident_refs, direct_cols, has_sel ? &d_surv_ids : nullptr)) {
        return finish_standard_with_sel();
    }

    DeviceTable mat_table;
    mat_table.row_count = out_rows;
    mat_table.device_id = state.device_id;
    mat_table.bindings = final_bindings;
    mat_table.columns.resize(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        mat_table.columns[s].logical_type = final_out_specs[s].logical_type;
        mat_table.columns[s].dtype = final_out_specs[s].dtype;
        mat_table.columns[s].row_count = out_rows;
        mat_table.columns[s].device_id = state.device_id;
    }
    for (size_t j = 0u; j < direct_slot_indices.size(); ++j) {
        mat_table.columns[direct_slot_indices[j]] = std::move(direct_cols[j]);
    }

    // Step 4: Evaluate projection outputs, fusing each conditional VARCHAR CASE into a single
    // conditional `GatherColumn` directly over the compressed store reference.
    DeviceColumn base_rids_col;
    base_rids_col.logical_type = LogicalType::INTEGER;
    base_rids_col.dtype = TENZZA_DTYPE_I32;
    base_rids_col.row_count = out_rows;
    base_rids_col.device_id = state.device_id;
    if (has_sel) {
        base_rids_col.data = d_surv_ids.Share();
    } else {
        base_rids_col.data = MakeArangeI32OnGpu(0LL, out_rows, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }

    auto is_store_col_all_valid = [&](const StoreColSpec &sp,
                                      const DeviceColumn &ref_col) -> bool {
        if (!ref_col.has_nulls) {
            return true;
        }
        if (src.tz && sp.cidx < src.tz->num_cols()) {
            const uint32_t nrgs = src.tz->rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, rg);
                if (cd.row_count > 0u &&
                    (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count != 0ULL)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    };

    DeviceTable out;
    out.row_count = out_rows;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(node.expressions.size());
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
    cse_cache.reserve(node.expressions.size());

    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        const Expression &e = *node.expressions[i];
        const bool cse_ok = IsExprEligibleForCse(e);
        if (cse_ok) {
            std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                               CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
            if (cit != cse_cache.end()) {
                out.columns.push_back(ShareColumn(out.columns[cit->second]));
                continue;
            }
        }
        if (case_specs[i].active) {
            const CondZeroLitVarcharCaseSpec &fc = case_specs[i];
            DeviceColumn cond =
                EvaluateExprOnGpu(state, mat_table, *fc.when_expr, ExprLoweringSite::PROJECTION);
            if (cond.IsStoreRef()) {
                EnsureFlatOnGpu(cond, state.device_id);
            }
            if (cond.dtype != TENZZA_DTYPE_BOOL) {
                cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
            }

            TenzzaExprProgramDesc idx_prog;
            std::memset(&idx_prog, 0, sizeof(idx_prog));
            idx_prog.num_instructions = 4u;
            idx_prog.output_reg = 3u;
            idx_prog.output_dtype = TENZZA_DTYPE_I32;
            idx_prog.num_inputs = 2u;
            idx_prog.max_live_regs = 4u;

            idx_prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
            idx_prog.instructions[0].dst_reg = 0u;
            idx_prog.instructions[0].src0_reg = 0u;
            idx_prog.instructions[0].result_type = TENZZA_DTYPE_I32;

            idx_prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
            idx_prog.instructions[1].dst_reg = 1u;
            idx_prog.instructions[1].src0_reg = 1u;
            idx_prog.instructions[1].result_type = TENZZA_DTYPE_BOOL;

            idx_prog.instructions[2].opcode = TENZZA_EOP_CONSTANT;
            idx_prog.instructions[2].dst_reg = 2u;
            idx_prog.instructions[2].result_type = TENZZA_DTYPE_I32;
            idx_prog.instructions[2].imm_i64 = -1LL;

            idx_prog.instructions[3].opcode = TENZZA_EOP_CASE_WHEN;
            idx_prog.instructions[3].dst_reg = 3u;
            idx_prog.instructions[3].src0_reg = 1u;
            idx_prog.instructions[3].src1_reg = fc.col_on_then ? 0u : 2u;
            idx_prog.instructions[3].src2_reg = fc.col_on_then ? 2u : 0u;
            idx_prog.instructions[3].result_type = TENZZA_DTYPE_I32;

            std::vector<const DeviceColumn *> idx_ins;
            idx_ins.reserve(2u);
            idx_ins.push_back(&base_rids_col);
            idx_ins.push_back(&cond);
            DeviceColumn gather_idx =
                RunCompiledProgramOnGpu(state, idx_prog, idx_ins, LogicalType::INTEGER);

            const StoreColSpec &src_sp = final_out_specs[fc.src_slot];
            const DeviceColumn &store_ref = resident_refs[src_sp.cidx];
            DeviceColumn res = GatherColumn(store_ref, gather_idx.data.As<int32_t>(),
                                                  out_rows, /*allow_null_sentinel=*/true,
                                                  state.device_id);
            state.RecordKernelLaunch(1ULL);
            res.logical_type = e.return_type;
            if (!fc.lit_is_null) {
                if (res.IsIndexedStoreRef()) {
                    EnsureFlatOnGpu(res, state.device_id);
                }
                if (is_store_col_all_valid(src_sp, store_ref)) {
                    res.has_nulls = false;
                    res.valid_bits.Reset();
                } else if (res.has_nulls && !res.valid_bits.Empty()) {
                    UnionValidBitmaskForCondEmptyStrOnGpu(state, res, cond, fc.col_on_then);
                }
            }
            const size_t out_idx = out.columns.size();
            out.columns.push_back(std::move(res));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
            continue;
        }

        const ExpressionClass ecls = e.GetExpressionClass();
        if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            idx_t col_idx = 0;
            if (mat_table.FindColumnByBinding(cr.binding, col_idx) &&
                col_idx < mat_table.columns.size() &&
                mat_table.columns[col_idx].logical_type == cr.return_type) {
                DeviceColumn shared = ShareColumn(mat_table.columns[col_idx]);
                shared.logical_type = cr.return_type;
                const size_t out_idx = out.columns.size();
                out.columns.push_back(std::move(shared));
                if (cse_ok) {
                    cse_cache[&e] = out_idx;
                }
                continue;
            }
        } else if (ecls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < mat_table.columns.size() &&
                mat_table.columns[br.index].logical_type == br.return_type) {
                DeviceColumn shared = ShareColumn(mat_table.columns[br.index]);
                shared.logical_type = br.return_type;
                const size_t out_idx = out.columns.size();
                out.columns.push_back(std::move(shared));
                if (cse_ok) {
                    cse_cache[&e] = out_idx;
                }
                continue;
            }
        }
        const size_t out_idx = out.columns.size();
        out.columns.push_back(
            EvaluateExprOnGpu(state, mat_table, e, ExprLoweringSite::PROJECTION));
        if (cse_ok) {
            cse_cache[&e] = out_idx;
        }
    }
    out_table = std::move(out);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
