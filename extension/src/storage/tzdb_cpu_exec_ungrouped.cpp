// SPDX-License-Identifier: Apache-2.0
// Shape 1 ungrouped fixed and linear aggregate executor for the `.tzdb` CPU fast path.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#include "storage/tzdb_cpu_exec_internal.hpp"
#include "storage/tzdb_rg_tristate_prune.hpp"

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace tzdb_cpu_detail {

namespace {

bool BuildUngroupedMetaReqs(DuckTableEntry &dt, const TzdbTableHandle &tz,
                            const TzdbCpuPlan &plan, std::vector<TzdbMetaAggReq> &reqs_out) {
    reqs_out.clear();
    const TzdbCpuScanSpec &scan = *plan.scan;
    if (plan.aggregates.empty()) return false;
    reqs_out.reserve(plan.aggregates.size());
    for (size_t a = 0u; a < plan.aggregates.size(); ++a) {
        const TzdbCpuAggregateSpec &spec = plan.aggregates[a];
        TzdbMetaAggReq req;
        req.return_type = spec.result_type;
        if (spec.kind == TzdbCpuAggKind::COUNT_STAR) {
            req.agg_op = TENZZA_AGG_OP_COUNT_STAR;
            reqs_out.push_back(std::move(req));
            continue;
        }
        if (spec.input_index < 0 ||
            static_cast<idx_t>(spec.input_index) >= scan.column_ids.size() ||
            static_cast<idx_t>(spec.input_index) >= scan.output_types.size() ||
            scan.column_ids[spec.input_index].IsVirtualColumn()) {
            return false;
        }
        const uint32_t cidx = static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[spec.input_index]).GetPrimaryIndex());
        if (cidx >= tz.num_cols()) return false;
        req.cidx = cidx;
        req.input_type = scan.output_types[spec.input_index];
        if (req.input_type.id() == LogicalTypeId::DECIMAL) {
            req.decimal_post_scale = DecimalType::GetScale(req.input_type);
        }
        switch (spec.kind) {
        case TzdbCpuAggKind::COUNT_VALUE: req.agg_op = TENZZA_AGG_OP_COUNT; break;
        case TzdbCpuAggKind::MIN: req.agg_op = TENZZA_AGG_OP_MIN; break;
        case TzdbCpuAggKind::MAX: req.agg_op = TENZZA_AGG_OP_MAX; break;
        case TzdbCpuAggKind::SUM:
            if (!tz.has_agg_stats()) return false;
            req.agg_op = TENZZA_AGG_OP_SUM_I128;
            break;
        case TzdbCpuAggKind::AVG:
            if (!tz.has_agg_stats()) return false;
            req.agg_op = TENZZA_AGG_OP_AVG;
            break;
        default:
            return false;
        }
        reqs_out.push_back(std::move(req));
    }
    return true;
}

bool TryEmitUngroupedMetaChunk(const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                               const vector<Value> &agg_vals, DataChunk &chunk,
                               TzdbCpuSourceState &state) {
    if (agg_vals.size() != plan.aggregates.size()) return false;
    vector<Value> out_row(plan.aggregate_output_indices.size());
    for (idx_t c = 0u; c < plan.aggregate_output_indices.size(); ++c) {
        if (!plan.ungrouped_affine_outputs.empty() &&
            plan.ungrouped_affine_outputs[c].base_sum_aggregate_index != DConstants::INVALID_INDEX) {
            const auto &aff = plan.ungrouped_affine_outputs[c];
            const Value &sum_v = agg_vals[aff.base_sum_aggregate_index];
            const Value &cnt_v = agg_vals[aff.count_aggregate_index];
            if (sum_v.IsNull() || cnt_v.IsNull()) {
                out_row[c] = Value(plan.types[c]);
                continue;
            }
            const int64_t cnt = BigIntValue::Get(cnt_v);
            if (cnt == 0LL) {
                out_row[c] = Value(plan.types[c]);
                continue;
            }
            hugeint_t base_sum = HugeIntValue::Get(sum_v);
            hugeint_t delta;
            if (!Hugeint::TryMultiply(Hugeint::Convert(aff.constant), Hugeint::Convert(cnt),
                                      delta) ||
                !Hugeint::TryAddInPlace(base_sum, delta)) {
                return false;
            }
            out_row[c] = Value::HUGEINT(base_sum);
            continue;
        }
        out_row[c] = agg_vals[plan.aggregate_output_indices[c]];
    }
    chunk.SetCardinality(1);
    for (idx_t c = 0u; c < out_row.size(); ++c) {
        chunk.SetValue(c, 0, out_row[c]);
    }
    AddStorageRgPruned(static_cast<int64_t>(tz.rg_count()));
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath(
            "fused", plan.ungrouped_affine_outputs.empty() ? "tzdb_cpu_ungrouped_agg"
                                                           : "tzdb_cpu_linear_agg");
    }
    return true;
}

bool CanResolveRgAggFromMetadata(const TzdbTableHandle &tz, const TzdbCpuAggregateSpec &spec,
                                 uint32_t cidx, uint32_t rg, UngroupedAggAccum &acc_out) {
    acc_out = UngroupedAggAccum();
    const uint32_t nrows = tz.row_count(rg);
    if (spec.kind == TzdbCpuAggKind::COUNT_STAR) {
        acc_out.count = static_cast<uint64_t>(nrows);
        return true;
    }
    if (cidx >= tz.num_cols()) return false;
    if (nrows == 0u) return true;
    const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
    const TzdbRgZoneMap &zm = cd.zone_map;
    if (zm.null_count > nrows) return false;
    const bool all_null = (cd.validity_mode == TZDB_VAL_ALL_NULL || zm.null_count >= nrows);
    const uint64_t vrows = all_null ? 0ULL : (static_cast<uint64_t>(nrows) - zm.null_count);
    if (spec.kind == TzdbCpuAggKind::COUNT_VALUE) {
        acc_out.count = vrows;
        return true;
    }
    if (vrows == 0ULL) {
        acc_out.count = 0ULL;
        return true;
    }
    if (spec.kind == TzdbCpuAggKind::MIN || spec.kind == TzdbCpuAggKind::MAX) {
        const TzdbColSchema &sc = tz.col_schema(cidx);
        if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.logical_type == TZDB_TYPE_HUGEINT ||
            IsTzdbFixedFloating(sc.logical_type) || !zm.has_min_max || zm.is_floating ||
            zm.is_unsigned || zm.min_i64 > zm.max_i64) {
            return false;
        }
        acc_out.count = vrows;
        acc_out.min_v = zm.min_i64;
        acc_out.max_v = zm.max_i64;
        return true;
    }
    if ((spec.kind == TzdbCpuAggKind::SUM || spec.kind == TzdbCpuAggKind::AVG) &&
        tz.has_agg_stats()) {
        std::vector<uint32_t> one_rg(1u, rg);
        RowGroupPruner::TableAggSummary as;
        if (!RowGroupPruner::ComputeTableAggSummaryTzdb(tz, cidx, spec.input_type, as, &one_rg) ||
            !as.valid || !as.has_sum || (as.is_unsigned && as.sum_hi < 0LL)) {
            return false;
        }
        acc_out.count = as.valid_count;
        acc_out.sum = static_cast<__int128>(
            (static_cast<unsigned __int128>(static_cast<uint64_t>(as.sum_hi)) << 64u) |
            static_cast<unsigned __int128>(as.sum_lo));
        return true;
    }
    return false;
}

} // namespace

bool IsShape1UngroupedEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                                      const TzdbCpuPlan &plan, bool gpu_ready,
                                      uint64_t &out_work_bytes, CpuPlanPruneHandoff &handoff) {
    out_work_bytes = 0ULL;
    const TzdbCpuScanSpec &scan = *plan.scan;
    if (plan.kind == TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN) {
        if (plan.linear_aggregate_specs.empty() ||
            plan.linear_aggregate_specs.size() != plan.types.size() ||
            !plan.string_filters.empty() || plan.string_case ||
            plan.temporal_key_expr.active) {
            return false;
        }
        if (!plan.linear_filter_fusion_selected &&
            (!plan.filter_clauses.empty() || plan.filter_root_index >= 0)) {
            return false;
        }
        for (size_t i = 0u; i < plan.types.size(); ++i) {
            if (plan.types[i].id() != LogicalTypeId::HUGEINT) return false;
        }
        if (plan.linear_input_index >= scan.output_types.size()) return false;
        const idx_t col_slot =
            scan.projection_ids.empty()
                ? plan.linear_input_index
                : (plan.linear_input_index < scan.projection_ids.size()
                       ? static_cast<idx_t>(scan.projection_ids[plan.linear_input_index])
                       : scan.column_ids.size());
        if (col_slot >= scan.column_ids.size() || scan.column_ids[col_slot].IsVirtualColumn()) {
            return false;
        }
        if (!IsCpuSupportedFixedType(scan.output_types[plan.linear_input_index])) return false;

        std::vector<TzdbCpuPredItem> lin_preds;
        std::vector<uint32_t> pred_cids;
        if (!ExtractLinearPreds(plan, dt, lin_preds, pred_cids)) return false;

        const StorageIndex si = TzdbCpuResolveStorageIndex(dt, scan.column_ids[col_slot]);
        std::vector<uint32_t> cols = pred_cids;
        cols.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
        if (gpu_ready && tz.total_rows() >= 1000000ULL &&
            AreAllFixedColsResidentInGpuStore(tz, cols)) {
            return false;
        }
        const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, cols);

        if (lin_preds.empty()) {
            out_work_bytes = total_col_comp;
            if (gpu_ready) {
                if (total_col_comp > kWarmCompCap) return false;
                uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                bool exceeded_inner = false;
                ComputeAllRgsWork(tz, cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                                  exceeded_inner);
                if (exceeded_inner) return false;
            } else {
                if (total_col_comp > kRleUngroupedCompCap) return false;
                if (total_col_comp > kSmallUngroupedCompCap) {
                    uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                    bool exceeded_inner = false;
                    ComputeAllRgsWork(tz, cols, std::numeric_limits<uint64_t>::max(), inner_bytes,
                                      rle_cnt, tot_chunks, exceeded_inner);
                    const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
                    if (!rle_dom) return false;
                }
            }
            handoff.has_linear_preds = true;
            handoff.linear_preds.clear();
            handoff.linear_pred_cids.clear();
            handoff.has_prune = false;
            return true;
        }

        if (!gpu_ready && total_col_comp <= kSmallUngroupedCompCap) {
            out_work_bytes = total_col_comp;
            handoff.has_linear_preds = true;
            handoff.linear_preds = std::move(lin_preds);
            handoff.linear_pred_cids = std::move(pred_cids);
            handoff.has_prune = false;
            return true;
        }

        RowGroupPruneResult pr;
        if (!PruneLinearTzdbRgsDirect(tz, dt, scan, lin_preds, pred_cids, pr)) return false;
        if (pr.surviving.empty()) {
            out_work_bytes = 0ULL;
            handoff.has_linear_preds = true;
            handoff.linear_preds = std::move(lin_preds);
            handoff.linear_pred_cids = std::move(pred_cids);
            handoff.has_prune = true;
            handoff.prune_result = std::move(pr);
            return true;
        }
        if (pr.pruned_rgs == 0u) {
            if (gpu_ready && total_col_comp > kWarmCompCap) return false;
            if (!gpu_ready && total_col_comp > kRleUngroupedCompCap) return false;
        }

        const uint64_t stop_comp = gpu_ready ? kWarmCompCap : kRleUngroupedCompCap;
        const uint64_t stop_inner =
            gpu_ready ? kWarmInnerCap : std::numeric_limits<uint64_t>::max();
        uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
        bool exceeded = false;
        ComputeSurvivingColWork(tz, cols, pr.surviving, stop_comp, stop_inner, comp_bytes,
                                inner_bytes, rle_cnt, tot_chunks, exceeded);
        out_work_bytes = comp_bytes;
        if (exceeded) return false;
        if (!gpu_ready) {
            const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
            const bool ok = (comp_bytes <= kSmallUngroupedCompCap) ||
                            (rle_dom && comp_bytes <= kRleUngroupedCompCap) ||
                            (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows &&
                             comp_bytes <= kPrunedGroupedCompCap);
            if (!ok) return false;
        }
        handoff.has_linear_preds = true;
        handoff.linear_preds = std::move(lin_preds);
        handoff.linear_pred_cids = std::move(pred_cids);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }

    if (plan.kind != TzdbCpuPlanKind::UNGROUPED_AGGREGATE_SCAN) return false;
    if (!scan.projection_ids.empty() || plan.aggregates.empty() ||
        plan.aggregate_output_indices.size() != plan.types.size() ||
        plan.temporal_key_expr.active ||
        !plan.string_filters.empty() || plan.string_case) {
        return false;
    }
    if (!plan.ungrouped_affine_outputs.empty()) {
        if (plan.ungrouped_affine_outputs.size() != plan.types.size()) return false;
        for (size_t i = 0u; i < plan.ungrouped_affine_outputs.size(); ++i) {
            const auto &aff = plan.ungrouped_affine_outputs[i];
            if (aff.base_sum_aggregate_index == DConstants::INVALID_INDEX) continue;
            if (plan.types[i] != LogicalType::HUGEINT ||
                aff.base_sum_aggregate_index >= plan.aggregates.size() ||
                aff.count_aggregate_index >= plan.aggregates.size() ||
                plan.aggregates[aff.base_sum_aggregate_index].kind !=
                    TzdbCpuAggKind::SUM ||
                plan.aggregates[aff.count_aggregate_index].kind !=
                    TzdbCpuAggKind::COUNT_VALUE) {
                return false;
            }
        }
    }

    TzdbCpuPredSet pset;
    if (!TzdbCpuExtractAllPredicates(plan, false, 8u, pset)) return false;
    if (pset.has_like || pset.has_nonempty_str) return false;

    std::vector<uint32_t> cols;
    bool has_value_agg = false;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        const StorageIndex si =
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot]);
        cols.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
    }
    for (size_t i = 0u; i < plan.aggregates.size(); ++i) {
        const TzdbCpuAggregateSpec &agg = plan.aggregates[i];
        const int32_t k = static_cast<int32_t>(agg.kind);
        if (k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR)) {
            if (agg.result_type != LogicalType::BIGINT) return false;
            continue;
        }
        has_value_agg = true;
        if (k != static_cast<int32_t>(TzdbCpuAggKind::COUNT_VALUE) && k != static_cast<int32_t>(TzdbCpuAggKind::SUM) &&
            k != static_cast<int32_t>(TzdbCpuAggKind::AVG) && k != static_cast<int32_t>(TzdbCpuAggKind::MIN) &&
            k != static_cast<int32_t>(TzdbCpuAggKind::MAX)) {
            return false;
        }
        if (agg.input_index < 0 ||
            static_cast<idx_t>(agg.input_index) >= scan.output_types.size() ||
            static_cast<idx_t>(agg.input_index) >= scan.column_ids.size() ||
            scan.column_ids[agg.input_index].IsVirtualColumn()) {
            return false;
        }
        if (!IsCpuSupportedFixedType(scan.output_types[agg.input_index])) {
            return false;
        }
        if (k == static_cast<int32_t>(TzdbCpuAggKind::SUM) && agg.result_type.id() != LogicalTypeId::HUGEINT &&
            agg.result_type.id() != LogicalTypeId::BIGINT) {
            return false;
        }
        if (k == static_cast<int32_t>(TzdbCpuAggKind::AVG) && agg.result_type.id() != LogicalTypeId::DOUBLE) {
            return false;
        }
        const StorageIndex si =
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[agg.input_index]);
        cols.push_back(static_cast<uint32_t>(si.GetPrimaryIndex()));
    }

    if (gpu_ready && has_value_agg && tz.total_rows() >= 1000000ULL &&
        AreAllFixedColsResidentInGpuStore(tz, cols)) {
        return false;
    }

    // Zero-chunk-read metadata eligibility (unfiltered or RG-ALL_MATCH via tri-state pruning).
    {
        std::vector<TzdbMetaAggReq> mreqs;
        if (BuildUngroupedMetaReqs(dt, tz, plan, mreqs)) {
            if (pset.fixed_preds.empty()) {
                vector<Value> mvals;
                if (EvalTzdbMetadataAggsToValues(tz, nullptr, mreqs, mvals)) {
                    out_work_bytes = 0ULL;
                    handoff.has_pred_set = true;
                    handoff.pred_set = std::move(pset);
                    handoff.has_prune = false;
                    return true;
                }
            } else {
                std::vector<uint32_t> pcids(pset.fixed_preds.size(), 0u);
                for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
                    pcids[i] = static_cast<uint32_t>(
                        TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                            .GetPrimaryIndex());
                }
                TzdbRgTriStateResult ts;
                vector<Value> mvals;
                if (ClassifyTzdbRgsTriStatePreds(tz, pset.fixed_preds, pcids, ts) &&
                    ts.all_surviving_match() &&
                    EvalTzdbMetadataAggsToValues(tz, &ts.all_match_rgs, mreqs, mvals)) {
                    out_work_bytes = 0ULL;
                    handoff.has_pred_set = true;
                    handoff.pred_set = std::move(pset);
                    handoff.has_prune = false;
                    return true;
                }
            }
        }
    }

    const uint64_t total_col_comp = SumUniqueColCompressedBytes(tz, cols);
    if (pset.fixed_preds.empty()) {
        out_work_bytes = total_col_comp;
        if (gpu_ready) {
            if (total_col_comp > kWarmCompCap) return false;
            uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
            bool exceeded_inner = false;
            ComputeAllRgsWork(tz, cols, kWarmInnerCap, inner_bytes, rle_cnt, tot_chunks,
                              exceeded_inner);
            if (exceeded_inner) return false;
        } else {
            if (total_col_comp > kRleUngroupedCompCap) return false;
            if (total_col_comp > kSmallUngroupedCompCap) {
                uint64_t inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
                bool exceeded_inner = false;
                ComputeAllRgsWork(tz, cols, std::numeric_limits<uint64_t>::max(), inner_bytes,
                                  rle_cnt, tot_chunks, exceeded_inner);
                const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
                if (!rle_dom) return false;
            }
        }
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = false;
        return true;
    }

    if (!gpu_ready && total_col_comp <= kSmallUngroupedCompCap) {
        out_work_bytes = total_col_comp;
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = false;
        return true;
    }

    RowGroupPruneResult pr;
    if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) return false;
    if (pr.surviving.empty()) {
        out_work_bytes = 0ULL;
        handoff.has_pred_set = true;
        handoff.pred_set = std::move(pset);
        handoff.has_prune = true;
        handoff.prune_result = std::move(pr);
        return true;
    }
    if (pr.pruned_rgs == 0u) {
        if (gpu_ready && total_col_comp > kWarmCompCap) return false;
        if (!gpu_ready && total_col_comp > kRleUngroupedCompCap) return false;
    }

    const uint64_t stop_comp = gpu_ready ? kWarmCompCap : kRleUngroupedCompCap;
    const uint64_t stop_inner =
        gpu_ready ? kWarmInnerCap : std::numeric_limits<uint64_t>::max();
    uint64_t comp_bytes = 0ULL, inner_bytes = 0ULL, rle_cnt = 0ULL, tot_chunks = 0ULL;
    bool exceeded = false;
    ComputeSurvivingColWork(tz, cols, pr.surviving, stop_comp, stop_inner, comp_bytes, inner_bytes,
                            rle_cnt, tot_chunks, exceeded);
    out_work_bytes = comp_bytes;
    if (exceeded) return false;
    if (!gpu_ready) {
        const bool rle_dom = (tot_chunks > 0ULL && rle_cnt * 2ULL >= tot_chunks);
        const bool ok = (comp_bytes <= kSmallUngroupedCompCap) ||
                        (rle_dom && comp_bytes <= kRleUngroupedCompCap) ||
                        (pr.pruned_rgs > 0u && pr.surviving_rows <= kPrunedMaxRows &&
                         comp_bytes <= kPrunedGroupedCompCap);
        if (!ok) return false;
    }
    handoff.has_pred_set = true;
    handoff.pred_set = std::move(pset);
    handoff.has_prune = true;
    handoff.prune_result = std::move(pr);
    return true;
}


bool ExecuteShape1Ungrouped(ExecutionContext &context, DuckTableEntry &dt,
                                   const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                                   DataChunk &chunk, TzdbCpuSourceState &state,
                                   CpuPlanPruneHandoff *handoff) {
    (void)context;
    const TzdbCpuScanSpec &scan = *plan.scan;
    if (plan.kind == TzdbCpuPlanKind::LINEAR_AGGREGATE_SCAN) {
        const idx_t col_slot = scan.projection_ids.empty()
                                   ? plan.linear_input_index
                                   : static_cast<idx_t>(scan.projection_ids[plan.linear_input_index]);
        const uint32_t val_cidx =
            static_cast<uint32_t>(TzdbCpuResolveStorageIndex(dt, scan.column_ids[col_slot]).GetPrimaryIndex());
        std::vector<TzdbCpuPredItem> lin_preds;
        std::vector<uint32_t> pred_cids;
        if (handoff && handoff->has_linear_preds) {
            lin_preds = std::move(handoff->linear_preds);
            pred_cids = std::move(handoff->linear_pred_cids);
        } else if (!ExtractLinearPreds(plan, dt, lin_preds, pred_cids)) {
            return false;
        }

        // Opt-in AGG_STATS zero-chunk-read fast path for LINEAR_AGGREGATE_SCAN.
        if (tz.has_agg_stats()) {
            TzdbRgTriStateResult lts;
            const bool meta_ok =
                lin_preds.empty() ||
                (ClassifyTzdbRgsTriStatePreds(tz, lin_preds, pred_cids, lts) &&
                 lts.all_surviving_match());
            if (meta_ok) {
                RowGroupPruner::TableAggSummary as;
                const std::vector<uint32_t> *rg_ptr = lin_preds.empty() ? nullptr : &lts.all_match_rgs;
                if (RowGroupPruner::ComputeTableAggSummaryTzdb(
                        tz, val_cidx, scan.output_types[plan.linear_input_index], as, rg_ptr) &&
                    as.valid && as.has_sum) {
                    hugeint_t base_sum;
                    base_sum.lower = as.sum_lo;
                    base_sum.upper = as.sum_hi;
                    vector<Value> out_values;
                    out_values.reserve(plan.linear_aggregate_specs.size());
                    bool lin_ok = true;
                    for (size_t i = 0u; i < plan.linear_aggregate_specs.size(); ++i) {
                        if (as.valid_count == 0ULL) {
                            out_values.push_back(Value(plan.types[i]));
                            continue;
                        }
                        const auto &spec = plan.linear_aggregate_specs[i];
                        hugeint_t scaled_sum, offset_term;
                        if (!Hugeint::TryMultiply(Hugeint::Convert(spec.scale), base_sum,
                                                  scaled_sum) ||
                            !Hugeint::TryMultiply(Hugeint::Convert(spec.offset),
                                                  Hugeint::Convert(static_cast<int64_t>(as.valid_count)),
                                                  offset_term) ||
                            !Hugeint::TryAddInPlace(scaled_sum, offset_term)) {
                            lin_ok = false;
                            break;
                        }
                        out_values.push_back(Value::HUGEINT(scaled_sum));
                    }
                    if (lin_ok) {
                        chunk.SetCardinality(1);
                        for (idx_t c = 0u; c < out_values.size(); ++c) chunk.SetValue(c, 0, out_values[c]);
                        AddStorageRgPruned(static_cast<int64_t>(tz.rg_count()));
                        SetStorageBackend("tzdb");
                        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
                        if (state.hook_state_ref) {
                            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_linear_agg");
                        }
                        return true;
                    }
                }
            }
        }

        RowGroupPruneResult pr;
        if (handoff && handoff->has_prune) {
            pr = std::move(handoff->prune_result);
        } else if (!PruneLinearTzdbRgsDirect(tz, dt, scan, lin_preds, pred_cids, pr)) {
            return false;
        }
        if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

        std::vector<uint32_t> rg_ids;
        rg_ids.reserve(pr.surviving.size());
        for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

        std::vector<uint32_t> uniq_cols = pred_cids;
        uniq_cols.push_back(val_cidx);
        std::sort(uniq_cols.begin(), uniq_cols.end());
        uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());

        std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>>
            col_inners;
        std::string err;
        for (size_t i = 0u; i < uniq_cols.size(); ++i) {
            if (!LoadInnerChunksBatch(tz, uniq_cols[i], rg_ids, col_inners[uniq_cols[i]], err)) {
                return false;
            }
        }

        const size_t nrg = rg_ids.size();
        std::vector<UngroupedAggAccum> rg_acc(nrg);
        std::atomic<bool> failed(false);
        const bool single_col_same =
            (uniq_cols.size() == 1u && lin_preds.size() <= 1u);

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            UngroupedAggAccum acc;
            if (single_col_same) {
                const TzdbChunkDesc &cd = tz.chunk(val_cidx, rg);
                const TzdbColSchema &sc = tz.col_schema(val_cidx);
                const auto &inptr = col_inners[val_cidx][ri];
                const TzdbCpuPredItem *pptr = lin_preds.empty() ? nullptr : &lin_preds[0];
                if (TryReduceSingleColCompressed(cd, sc, inptr ? inptr->data() : nullptr,
                                                 inptr ? static_cast<uint32_t>(inptr->size()) : 0u,
                                                 pptr, false, acc)) {
                    rg_acc[ri] = acc;
                    return;
                }
            }
            std::vector<int64_t> vdata;
            std::vector<uint64_t> vvbits;
            bool v_all_valid = false, v_all_null = false;
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, val_cidx, rg, col_inners[val_cidx][ri], vdata, vvbits,
                                         v_all_valid, v_all_null, lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const uint32_t nrows = tz.row_count(rg);
            if (v_all_null || nrows == 0u) return;

            std::vector<uint8_t> mask;
            if (!lin_preds.empty()) {
                mask.assign(nrows, 1u);
                for (size_t p = 0u; p < lin_preds.size(); ++p) {
                    const uint32_t pc = pred_cids[p];
                    std::vector<int64_t> pvals;
                    std::vector<uint64_t> pvbits;
                    bool pall_valid = false, pall_null = false;
                    if (pc == val_cidx) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            if (!mask[r]) continue;
                            const bool ok = v_all_valid || BitValid(vvbits.data(), r);
                            if (!EvalFixedPred(lin_preds[p].op, lin_preds[p].in_count,
                                               lin_preds[p].vals, ok, vdata[r])) {
                                mask[r] = 0u;
                            }
                        }
                    } else {
                        if (!DecodeFixedRgInnerToI64(tz, pc, rg, col_inners[pc][ri], pvals, pvbits,
                                                     pall_valid, pall_null, lerr)) {
                            failed.store(true, std::memory_order_release);
                            return;
                        }
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            if (!mask[r]) continue;
                            const bool ok = !pall_null && (pall_valid || BitValid(pvbits.data(), r));
                            if (!EvalFixedPred(lin_preds[p].op, lin_preds[p].in_count,
                                               lin_preds[p].vals, ok, ok ? pvals[r] : 0LL)) {
                                mask[r] = 0u;
                            }
                        }
                    }
                }
            }
            if (mask.empty() && v_all_valid) {
                __int128 s = 0;
                for (uint32_t r = 0u; r < nrows; ++r) s += vdata[r];
                acc.count = nrows;
                acc.sum = s;
            } else {
                for (uint32_t r = 0u; r < nrows; ++r) {
                    if (!mask.empty() && !mask[r]) continue;
                    if (!v_all_valid && !BitValid(vvbits.data(), r)) continue;
                    acc.count += 1ULL;
                    acc.sum += vdata[r];
                }
            }
            rg_acc[ri] = acc;
        });
        if (failed.load(std::memory_order_acquire)) return false;

        __int128 total_sum = 0;
        uint64_t total_cnt = 0ULL;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            total_sum += rg_acc[ri].sum;
            total_cnt += rg_acc[ri].count;
        }
        hugeint_t base_sum;
        base_sum.lower = static_cast<uint64_t>(total_sum);
        base_sum.upper = static_cast<int64_t>(total_sum >> 64);

        vector<Value> out_values;
        out_values.reserve(plan.linear_aggregate_specs.size());
        for (size_t i = 0u; i < plan.linear_aggregate_specs.size(); ++i) {
            if (total_cnt == 0ULL) {
                out_values.push_back(Value(plan.types[i]));
                continue;
            }
            const auto &spec = plan.linear_aggregate_specs[i];
            hugeint_t scaled_sum;
            hugeint_t offset_term;
            if (!Hugeint::TryMultiply(Hugeint::Convert(spec.scale), base_sum, scaled_sum) ||
                !Hugeint::TryMultiply(Hugeint::Convert(spec.offset),
                                      Hugeint::Convert(static_cast<int64_t>(total_cnt)),
                                      offset_term) ||
                !Hugeint::TryAddInPlace(scaled_sum, offset_term)) {
                return false;
            }
            out_values.push_back(Value::HUGEINT(scaled_sum));
        }

        chunk.SetCardinality(1);
        for (idx_t c = 0u; c < out_values.size(); ++c) {
            chunk.SetValue(c, 0, out_values[c]);
        }
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_linear_agg");
        }
        return true;
    }

    // UNGROUPED_AGGREGATE_SCAN
    TzdbCpuPredSet pset;
    if (handoff && handoff->has_pred_set) {
        pset = std::move(handoff->pred_set);
    } else if (!TzdbCpuExtractAllPredicates(plan, false, 8u, pset)) {
        return false;
    }

    std::vector<uint32_t> pred_cids(pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
    }

    // Tri-state ZoneMap classification + zero-chunk-read metadata summary fast path.
    TzdbRgTriStateResult ts;
    const bool have_ts =
        !pset.fixed_preds.empty() && ClassifyTzdbRgsTriStatePreds(tz, pset.fixed_preds, pred_cids, ts);
    {
        std::vector<TzdbMetaAggReq> mreqs;
        if ((pset.fixed_preds.empty() || (have_ts && ts.all_surviving_match())) &&
            BuildUngroupedMetaReqs(dt, tz, plan, mreqs)) {
            vector<Value> mvals;
            const std::vector<uint32_t> *rg_ptr =
                pset.fixed_preds.empty() ? nullptr : &ts.all_match_rgs;
            if (EvalTzdbMetadataAggsToValues(tz, rg_ptr, mreqs, mvals) &&
                TryEmitUngroupedMetaChunk(tz, plan, mvals, chunk, state)) {
                return true;
            }
        }
    }

    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, scan, pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    std::vector<uint32_t> rg_ids;
    rg_ids.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

    std::vector<uint32_t> uniq_cols;
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        uniq_cols.push_back(pred_cids[i]);
    }
    const size_t num_aggs = plan.aggregates.size();
    std::vector<int32_t> agg_cids(num_aggs, -1);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (plan.aggregates[a].kind != TzdbCpuAggKind::COUNT_STAR) {
            const uint32_t cidx = static_cast<uint32_t>(
                TzdbCpuResolveStorageIndex(dt, scan.column_ids[plan.aggregates[a].input_index])
                    .GetPrimaryIndex());
            agg_cids[a] = static_cast<int32_t>(cidx);
            uniq_cols.push_back(cidx);
        }
    }
    std::sort(uniq_cols.begin(), uniq_cols.end());
    uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());
    const size_t nuniq = uniq_cols.size();

    auto find_uniq_slot = [&](uint32_t cidx) -> size_t {
        auto it = std::lower_bound(uniq_cols.begin(), uniq_cols.end(), cidx);
        return static_cast<size_t>(it - uniq_cols.begin());
    };
    std::vector<size_t> pred_uniq_slot(pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < pset.fixed_preds.size(); ++i) {
        pred_uniq_slot[i] = find_uniq_slot(pred_cids[i]);
    }
    std::vector<int32_t> agg_uniq_slot(num_aggs, -1);
    std::vector<uint8_t> col_need_minmax(nuniq, 0u);
    std::vector<uint8_t> col_need_sum(nuniq, 0u);
    bool any_minmax_agg = false;
    bool any_sum_agg = false;
    bool any_non_star_agg = false;
    for (size_t a = 0u; a < num_aggs; ++a) {
        const int32_t k = static_cast<int32_t>(plan.aggregates[a].kind);
        const bool k_mm = (k == static_cast<int32_t>(TzdbCpuAggKind::MIN) || k == static_cast<int32_t>(TzdbCpuAggKind::MAX));
        const bool k_sum = (k == static_cast<int32_t>(TzdbCpuAggKind::SUM) || k == static_cast<int32_t>(TzdbCpuAggKind::AVG));
        if (k_mm) any_minmax_agg = true;
        if (k_sum) any_sum_agg = true;
        if (agg_cids[a] >= 0) {
            any_non_star_agg = true;
            const size_t u = find_uniq_slot(static_cast<uint32_t>(agg_cids[a]));
            agg_uniq_slot[a] = static_cast<int32_t>(u);
            if (k_mm) col_need_minmax[u] = 1u;
            if (k_sum) col_need_sum[u] = 1u;
        }
    }

    const size_t nrg = rg_ids.size();
    const bool use_tristate_skip =
        have_ts && ts.has_all_match() && !pset.fixed_preds.empty() && nrg > 0u;
    std::vector<uint8_t> rg_is_all_match(nrg, 0u);
    std::vector<uint32_t> partial_load_rgs;
    std::vector<int32_t> rg_to_partial_pos(nrg, -1);
    std::vector<uint8_t> col_used_by_agg(nuniq, 0u);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (agg_uniq_slot[a] >= 0) col_used_by_agg[static_cast<size_t>(agg_uniq_slot[a])] = 1u;
    }
    if (use_tristate_skip) {
        partial_load_rgs.reserve(nrg);
        for (size_t ri = 0u; ri < nrg; ++ri) {
            const uint32_t rg = rg_ids[ri];
            if (rg < ts.rg_states.size() && ts.rg_states[rg] == TzdbRgTriState::ALL_MATCH) {
                rg_is_all_match[ri] = 1u;
            } else {
                rg_to_partial_pos[ri] = static_cast<int32_t>(partial_load_rgs.size());
                partial_load_rgs.push_back(rg);
            }
        }
    }

    std::vector<std::vector<std::shared_ptr<const std::vector<uint8_t>>>> col_inners(nuniq);
    std::vector<uint8_t> col_partial_only(nuniq, 0u);
    std::string err;
    for (size_t u = 0u; u < nuniq; ++u) {
        if (use_tristate_skip && col_used_by_agg[u] == 0u) {
            col_partial_only[u] = 1u;
            if (!partial_load_rgs.empty() &&
                !LoadInnerChunksBatch(tz, uniq_cols[u], partial_load_rgs, col_inners[u], err)) {
                return false;
            }
        } else if (!LoadInnerChunksBatch(tz, uniq_cols[u], rg_ids, col_inners[u], err)) {
            return false;
        }
    }

    std::atomic<bool> failed(false);
    const bool no_filters = pset.fixed_preds.empty();

    std::vector<UngroupedAggAccum> total(num_aggs);

    if (no_filters) {
        uint64_t total_star_rows = 0ULL;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            total_star_rows += static_cast<uint64_t>(tz.row_count(rg_ids[ri]));
        }
        std::vector<UngroupedAggAccum> col_total(nuniq);
        if (nuniq > 0u) {
            std::vector<UngroupedAggAccum> rg_col_acc(nrg * nuniq);
            TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
                if (failed.load(std::memory_order_acquire)) return;
                const uint32_t rg = rg_ids[ri];
                const uint32_t nrows = tz.row_count(rg);
                if (nrows == 0u) return;
                UngroupedAggAccum *row_acc = rg_col_acc.data() + ri * nuniq;
                for (size_t u = 0u; u < nuniq; ++u) {
                    const uint32_t cidx = uniq_cols[u];
                    const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                    const TzdbColSchema &sc = tz.col_schema(cidx);
                    const auto &inptr = col_inners[u][ri];
                    const bool need_mm = (col_need_minmax[u] != 0u);
                    const bool need_sum = (col_need_sum[u] != 0u);
                    UngroupedAggAccum &acc = row_acc[u];
                    if (TryReduceSingleColCompressed(
                            cd, sc, inptr ? inptr->data() : nullptr,
                            inptr ? static_cast<uint32_t>(inptr->size()) : 0u, nullptr, need_mm,
                            acc, need_sum)) {
                        continue;
                    }
                    std::vector<int64_t> vals;
                    std::vector<uint64_t> vbits;
                    bool all_valid = false, all_null = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, cidx, rg, inptr, vals, vbits, all_valid,
                                                 all_null, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    if (!all_null) {
                        if (all_valid) {
                            __int128 s = 0;
                            int64_t mn = std::numeric_limits<int64_t>::max();
                            int64_t mx = std::numeric_limits<int64_t>::min();
                            if (!need_mm && !need_sum) {
                                acc.count = nrows;
                            } else if (!need_mm) {
                                for (uint32_t r = 0u; r < nrows; ++r) s += vals[r];
                                acc.count = nrows;
                                acc.sum = s;
                            } else {
                                for (uint32_t r = 0u; r < nrows; ++r) {
                                    const int64_t v = vals[r];
                                    if (need_sum) s += v;
                                    if (v < mn) mn = v;
                                    if (v > mx) mx = v;
                                }
                                acc.count = nrows;
                                acc.sum = s;
                                acc.min_v = mn;
                                acc.max_v = mx;
                            }
                        } else {
                            for (uint32_t r = 0u; r < nrows; ++r) {
                                if (!BitValid(vbits.data(), r)) continue;
                                const int64_t v = vals[r];
                                acc.count += 1ULL;
                                if (need_sum) acc.sum += v;
                                if (need_mm) {
                                    if (v < acc.min_v) acc.min_v = v;
                                    if (v > acc.max_v) acc.max_v = v;
                                }
                            }
                        }
                    }
                }
            });
            if (failed.load(std::memory_order_acquire)) return false;

            for (size_t ri = 0u; ri < nrg; ++ri) {
                const UngroupedAggAccum *row_acc = rg_col_acc.data() + ri * nuniq;
                for (size_t u = 0u; u < nuniq; ++u) {
                    const UngroupedAggAccum &src = row_acc[u];
                    if (src.count == 0ULL) continue;
                    col_total[u].count += src.count;
                    col_total[u].sum += src.sum;
                    if (src.min_v < col_total[u].min_v) col_total[u].min_v = src.min_v;
                    if (src.max_v > col_total[u].max_v) col_total[u].max_v = src.max_v;
                }
            }
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (plan.aggregates[a].kind == TzdbCpuAggKind::COUNT_STAR) {
                total[a].count = total_star_rows;
            } else {
                total[a] = col_total[static_cast<size_t>(agg_uniq_slot[a])];
            }
        }
    } else {
        // Fast compressed path when single predicate column and all aggregates are COUNT(*) or on
        // the same column (excluding IS NULL when non-COUNT(*) aggregates are present).
        bool single_pred_all_same_or_star = (pset.fixed_preds.size() == 1u);
        if (single_pred_all_same_or_star &&
            pset.fixed_preds[0].op == kCpuPredIsNull && any_non_star_agg) {
            single_pred_all_same_or_star = false;
        }
        if (single_pred_all_same_or_star) {
            for (size_t a = 0u; a < num_aggs; ++a) {
                if (agg_cids[a] >= 0 && static_cast<uint32_t>(agg_cids[a]) != pred_cids[0]) {
                    single_pred_all_same_or_star = false;
                    break;
                }
            }
        }

        std::vector<UngroupedAggAccum> rg_aggs(nrg * num_aggs);
        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;
            UngroupedAggAccum *row_aggs = rg_aggs.data() + ri * num_aggs;

            // Tri-state ALL_MATCH RG: skip all filter evaluation and reduce unconditionally
            // (using zero-decode ZoneMap/AggStats per RG whenever available).
            if (use_tristate_skip && rg_is_all_match[ri] != 0u) {
                for (size_t a = 0u; a < num_aggs; ++a) {
                    const uint32_t ac = (agg_cids[a] >= 0) ? static_cast<uint32_t>(agg_cids[a]) : 0u;
                    if (CanResolveRgAggFromMetadata(tz, plan.aggregates[a], ac, rg, row_aggs[a])) {
                        continue;
                    }
                    const size_t au = static_cast<size_t>(agg_uniq_slot[a]);
                    const TzdbChunkDesc &cd = tz.chunk(ac, rg);
                    const TzdbColSchema &sc = tz.col_schema(ac);
                    const auto &inptr = col_inners[au][ri];
                    const bool need_mm = (col_need_minmax[au] != 0u);
                    const bool need_sum = (col_need_sum[au] != 0u);
                    if (TryReduceSingleColCompressed(
                            cd, sc, inptr ? inptr->data() : nullptr,
                            inptr ? static_cast<uint32_t>(inptr->size()) : 0u, nullptr, need_mm,
                            row_aggs[a], need_sum)) {
                        continue;
                    }
                    std::vector<int64_t> vals;
                    std::vector<uint64_t> vbits;
                    bool av = false, an = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, ac, rg, inptr, vals, vbits, av, an, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    if (!an) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            if (!av && !BitValid(vbits.data(), r)) continue;
                            const int64_t v = vals[r];
                            row_aggs[a].count += 1ULL;
                            if (need_sum) row_aggs[a].sum += v;
                            if (need_mm) {
                                if (v < row_aggs[a].min_v) row_aggs[a].min_v = v;
                                if (v > row_aggs[a].max_v) row_aggs[a].max_v = v;
                            }
                        }
                    }
                }
                return;
            }

            auto chunk_for_col = [&](size_t u) -> const std::shared_ptr<const std::vector<uint8_t>> & {
                const size_t pos =
                    col_partial_only[u] ? static_cast<size_t>(rg_to_partial_pos[ri]) : ri;
                return col_inners[u][pos];
            };

            if (single_pred_all_same_or_star) {
                const uint32_t pc = pred_cids[0];
                const size_t pu = pred_uniq_slot[0];
                const TzdbChunkDesc &cd = tz.chunk(pc, rg);
                const TzdbColSchema &sc = tz.col_schema(pc);
                const auto &inptr = chunk_for_col(pu);
                UngroupedAggAccum acc;
                if (TryReduceSingleColCompressed(cd, sc, inptr ? inptr->data() : nullptr,
                                                 inptr ? static_cast<uint32_t>(inptr->size()) : 0u,
                                                 &pset.fixed_preds[0], any_minmax_agg, acc,
                                                 any_sum_agg)) {
                    for (size_t a = 0u; a < num_aggs; ++a) row_aggs[a] = acc;
                    return;
                }
            }

            // General filtered RG evaluation (flat dense per-column arrays, zero unordered_map)
            std::vector<uint8_t> mask(nrows, 1u);
            uint32_t surv_rows = nrows;
            std::vector<uint8_t> decoded_flag(nuniq, 0u); // bit 0=decoded, bit 1=all_valid, bit 2=all_null
            std::vector<std::vector<int64_t>> decoded_vals(nuniq);
            std::vector<std::vector<uint64_t>> decoded_vbits(nuniq);

            for (size_t p = 0u; p < pset.fixed_preds.size() && surv_rows > 0u; ++p) {
                const uint32_t pc = pred_cids[p];
                const size_t pu = pred_uniq_slot[p];
                if ((decoded_flag[pu] & 1u) == 0u) {
                    bool av = false, an = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, pc, rg, chunk_for_col(pu), decoded_vals[pu],
                                                 decoded_vbits[pu], av, an, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    decoded_flag[pu] = static_cast<uint8_t>(1u | (av ? 2u : 0u) | (an ? 4u : 0u));
                }
                const auto &pvals = decoded_vals[pu];
                const auto &pvbits = decoded_vbits[pu];
                const bool av = (decoded_flag[pu] & 2u) != 0u;
                const bool an = (decoded_flag[pu] & 4u) != 0u;
                uint32_t next_surv = 0u;
                for (uint32_t r = 0u; r < nrows; ++r) {
                    if (!mask[r]) continue;
                    const bool ok = !an && (av || BitValid(pvbits.data(), r));
                    if (!EvalFixedPred(pset.fixed_preds[p].op, pset.fixed_preds[p].in_count,
                                       pset.fixed_preds[p].vals, ok, ok ? pvals[r] : 0LL)) {
                        mask[r] = 0u;
                    } else {
                        ++next_surv;
                    }
                }
                surv_rows = next_surv;
            }
            if (surv_rows == 0u) return;

            for (size_t a = 0u; a < num_aggs; ++a) {
                const int32_t kind = static_cast<int32_t>(plan.aggregates[a].kind);
                if (kind == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR)) {
                    row_aggs[a].count = surv_rows;
                    continue;
                }
                const uint32_t ac = static_cast<uint32_t>(agg_cids[a]);
                const size_t au = static_cast<size_t>(agg_uniq_slot[a]);
                if ((decoded_flag[au] & 1u) == 0u) {
                    bool av = false, an = false;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, ac, rg, chunk_for_col(au), decoded_vals[au],
                                                 decoded_vbits[au], av, an, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    decoded_flag[au] = static_cast<uint8_t>(1u | (av ? 2u : 0u) | (an ? 4u : 0u));
                }
                const auto &avals = decoded_vals[au];
                const auto &avbits = decoded_vbits[au];
                const bool av = (decoded_flag[au] & 2u) != 0u;
                const bool an = (decoded_flag[au] & 4u) != 0u;
                if (an) continue;
                UngroupedAggAccum &acc = row_aggs[a];
                for (uint32_t r = 0u; r < nrows; ++r) {
                    if (!mask[r]) continue;
                    if (!av && !BitValid(avbits.data(), r)) continue;
                    const int64_t v = avals[r];
                    acc.count += 1ULL;
                    acc.sum += v;
                    if (v < acc.min_v) acc.min_v = v;
                    if (v > acc.max_v) acc.max_v = v;
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        for (size_t ri = 0u; ri < nrg; ++ri) {
            const UngroupedAggAccum *row_aggs = rg_aggs.data() + ri * num_aggs;
            for (size_t a = 0u; a < num_aggs; ++a) {
                const UngroupedAggAccum &src = row_aggs[a];
                if (src.count == 0ULL) continue;
                total[a].count += src.count;
                total[a].sum += src.sum;
                if (src.min_v < total[a].min_v) total[a].min_v = src.min_v;
                if (src.max_v > total[a].max_v) total[a].max_v = src.max_v;
            }
        }
    }

    chunk.SetCardinality(1);
    for (idx_t c = 0u; c < plan.aggregate_output_indices.size(); ++c) {
        if (!plan.ungrouped_affine_outputs.empty() &&
            plan.ungrouped_affine_outputs[c].base_sum_aggregate_index != DConstants::INVALID_INDEX) {
            const auto &aff = plan.ungrouped_affine_outputs[c];
            const UngroupedAggAccum &base_acc = total[aff.base_sum_aggregate_index];
            const UngroupedAggAccum &cnt_acc = total[aff.count_aggregate_index];
            if (base_acc.count == 0ULL) {
                chunk.SetValue(c, 0, Value(plan.types[c]));
            } else {
                hugeint_t base_sum;
                base_sum.lower = static_cast<uint64_t>(base_acc.sum);
                base_sum.upper = static_cast<int64_t>(base_acc.sum >> 64);
                hugeint_t delta;
                if (!Hugeint::TryMultiply(Hugeint::Convert(aff.constant),
                                          Hugeint::Convert(static_cast<int64_t>(cnt_acc.count)),
                                          delta) ||
                    !Hugeint::TryAddInPlace(base_sum, delta)) {
                    return false;
                }
                chunk.SetValue(c, 0, Value::HUGEINT(base_sum));
            }
            continue;
        }
        const idx_t a = plan.aggregate_output_indices[c];
        const TzdbCpuAggregateSpec &spec = plan.aggregates[a];
        const UngroupedAggAccum &acc = total[a];
        const int32_t k = static_cast<int32_t>(spec.kind);
        if (k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR) || k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_VALUE)) {
            chunk.SetValue(c, 0, Value::BIGINT(static_cast<int64_t>(acc.count)));
        } else if (acc.count == 0ULL) {
            chunk.SetValue(c, 0, Value(spec.result_type));
        } else if (k == static_cast<int32_t>(TzdbCpuAggKind::SUM)) {
            if (spec.result_type.id() == LogicalTypeId::BIGINT) {
                chunk.SetValue(c, 0, Value::BIGINT(static_cast<int64_t>(acc.sum)));
            } else {
                hugeint_t h;
                h.lower = static_cast<uint64_t>(acc.sum);
                h.upper = static_cast<int64_t>(acc.sum >> 64);
                chunk.SetValue(c, 0, Value::HUGEINT(h));
            }
        } else if (k == static_cast<int32_t>(TzdbCpuAggKind::AVG)) {
            chunk.SetValue(c, 0,
                           Value::DOUBLE(static_cast<double>(acc.sum) /
                                         static_cast<double>(acc.count)));
        } else if (k == static_cast<int32_t>(TzdbCpuAggKind::MIN)) {
            chunk.SetValue(c, 0, MakeTypedFixedValue(spec.result_type, acc.min_v));
        } else if (k == static_cast<int32_t>(TzdbCpuAggKind::MAX)) {
            chunk.SetValue(c, 0, MakeTypedFixedValue(spec.result_type, acc.max_v));
        } else {
            return false;
        }
    }
    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath(
            "fused", plan.ungrouped_affine_outputs.empty() ? "tzdb_cpu_ungrouped_agg"
                                                           : "tzdb_cpu_linear_agg");
    }
    return true;
}


} // namespace tzdb_cpu_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
