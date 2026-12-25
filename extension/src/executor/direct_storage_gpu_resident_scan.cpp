// SPDX-License-Identifier: Apache-2.0
// Zero-bounce Direct Storage GPU Resident Scan pipeline for local Parquet and delete-free
// local Iceberg tables (Stage 0 ZoneMap/Bloom/PageIndex -> Stage 1 Filter-First & SIP Bloom
// -> Stage 2 surviving RG payload -> GPU VRAM DeviceTable with VARCHAR_DICT_TRANSIENT).
// Delegates Thrift PageHeader parsing, Bloom evaluation, and GPU page decoding to
// `storage/parquet_gpu_page_decoder.hpp`.
// Strict -std=c++11; ZERO optimizer/ includes; Tier-2 policy via PhysicalNodePlan/ExecutionTier; ZERO libcufile link.

#include "executor/direct_storage_gpu_scan.hpp"

#include "abi/column_bridge.hpp"
#include "abi/lakehouse_gpu_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_join_sip.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/parquet_gpu_page_decoder.hpp"
#include "storage/parquet_multi_file_adapter.hpp"
#include "storage/parquet_skip_index.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool SetFailOpt(std::string *out, const std::string &msg) {
    if (out != nullptr) {
        *out = msg;
    }
    return false;
}

void MergeBatchDecodeStats(const ParquetGpuBatchDecodeStats &batch,
                           DirectStorageScanTelemetry &telemetry) {
    if (batch.transport_updated) {
        telemetry.transport = batch.transport;
    }
    telemetry.gpu_decompressed_pages += batch.gpu_decompressed_pages;
    if (batch.used_gpu_codec) {
        telemetry.used_gpu_codec = true;
    }
    if (batch.used_gpu_resident_decode) {
        telemetry.used_gpu_resident_decode = true;
    }
}

} // namespace

bool EvalDirectParquetBloomOnTableFilter(const OpenedDirectStorageSource &opened, uint32_t blk,
                                         uint32_t phys_col, const TableFilter &tf,
                                         const LogicalType &col_type) {
    return EvalParquetBloomOnTableFilter(
        ParquetGpuSourceRef(opened.parquet_single.get(), opened.parquet_multi.get()), blk, phys_col,
        tf, col_type);
}

void PushFilterExpressionsToDirectStorageScan(ExecNode &scan_node,
                                              const vector<unique_ptr<Expression>> &expressions) {
    PushExpressionsToDirectStorageTableFilters(scan_node.output_bindings, scan_node.direct_storage,
                                               expressions);
}

bool ScanDirectExternalStorageToDeviceTable(ExecRuntimeState &state, const ExecNode &scan_node,
                                            DeviceTable &out_table,
                                            DirectStorageScanTelemetry *telemetry_out,
                                            std::string *fail_reason) {
    out_table = DeviceTable();
    DirectStorageScanTelemetry local_tel;
    const DirectStorageScanSpec &spec = scan_node.direct_storage;
    if (state.device_id < 0) return SetFailOpt(fail_reason, "invalid GPU device_id");
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const LakehouseGpuApiTable &lapi = GetLakehouseGpuApi();
    if (!papi.HasCorePrimitives() || !lapi.HasParquetDecodeApi()) {
        return SetFailOpt(fail_reason, "GPU primitives or Parquet GPU decode ABI unavailable");
    }
    OpenedDirectStorageSource opened;
    std::string open_err;
    if (!OpenDirectStorageAdapters(state.exec_ctx.client, spec, opened, open_err) || !opened.source) {
        return SetFailOpt(fail_reason, open_err.empty() ? "OpenDirectStorageAdapters failed" : open_err);
    }
    if (opened.backend != StorageBackendKind::PARQUET && opened.backend != StorageBackendKind::ICEBERG) {
        return SetFailOpt(fail_reason, "non-Parquet backend uses direct fallback scan");
    }

    const ParquetGpuSourceRef pq_source(opened.parquet_single.get(), opened.parquet_multi.get());
    ScopedLakehouseFdReleaseSet fd_guard;
    CompressedStorageSource *source = opened.source;
    const uint32_t src_col_count = source->GetColumnCount();
    const uint32_t gpu_codec_caps = papi.HasGpuCodecApi() ? papi.gpu_codec_probe() : 0u;
    local_tel.backend = opened.backend;
    local_tel.transport = source->TransportKind();
    IoTransportKind probed_tr = local_tel.transport;
    if (lapi.HasIoApi() && LakehouseGpuProbeTransport(state.device_id, probed_tr)) {
        local_tel.transport = probed_tr;
    }

    vector<LogicalType> out_types = spec.output_types.empty() ? scan_node.output_types : spec.output_types;
    vector<ColumnIndex> proj_cidxs;
    if (!spec.projection_ids.empty()) {
        for (size_t i = 0u; i < spec.projection_ids.size(); ++i) {
            if (spec.projection_ids[i] >= spec.column_ids.size()) return SetFailOpt(fail_reason, "projection_id OOB");
            proj_cidxs.push_back(spec.column_ids[spec.projection_ids[i]]);
        }
    } else {
        proj_cidxs = spec.column_ids;
    }
    if (out_types.size() != proj_cidxs.size()) {
        if (!(out_types.empty() && proj_cidxs.size() == 1u && proj_cidxs[0].IsEmptyColumn())) {
            return SetFailOpt(fail_reason, "output_types mismatch with scan projection");
        }
        proj_cidxs.clear();
    }

    enum class OutPlanKind : uint8_t { PHYSICAL = 0, EMPTY = 1, ROW_ID = 2 };
    struct OutColSpec { OutPlanKind kind; uint32_t phys_col; LogicalType type; };
    std::vector<OutColSpec> out_plan(proj_cidxs.size());
    std::unordered_map<uint32_t, size_t> phys_to_s1, phys_to_s2;
    std::vector<uint32_t> s1_cols, s2_cols;
    auto add_s1 = [&](uint32_t pcol, size_t &slot) -> bool {
        if (pcol >= src_col_count || pcol >= spec.returned_types.size()) {
            return SetFailOpt(fail_reason, "Stage-1 physical column OOB");
        }
        auto it = phys_to_s1.find(pcol);
        if (it != phys_to_s1.end()) { slot = it->second; return true; }
        slot = s1_cols.size(); phys_to_s1[pcol] = slot; s1_cols.push_back(pcol); return true;
    };
    for (size_t i = 0u; i < proj_cidxs.size(); ++i) {
        const ColumnIndex &ci = proj_cidxs[i];
        out_plan[i].type = out_types[i]; out_plan[i].phys_col = 0u;
        if (ci.HasChildren()) return SetFailOpt(fail_reason, "nested subfield ineligible");
        if (ci.IsEmptyColumn()) out_plan[i].kind = OutPlanKind::EMPTY;
        else if (ci.IsRowIdColumn()) out_plan[i].kind = OutPlanKind::ROW_ID;
        else if (ci.IsVirtualColumn()) return SetFailOpt(fail_reason, "virtual column ineligible");
        else {
            out_plan[i].kind = OutPlanKind::PHYSICAL;
            out_plan[i].phys_col = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (out_plan[i].phys_col >= src_col_count || out_plan[i].phys_col >= spec.returned_types.size()) {
                return SetFailOpt(fail_reason, "projected physical column OOB");
            }
        }
    }

    struct S1Filter { uint32_t phys_col; size_t s1_slot; LogicalType col_type; const TableFilter *filter; };
    std::vector<S1Filter> bound_filters;
    vector<unique_ptr<Expression>> gpu_filter_exprs;
    if (spec.table_filters) {
        for (auto it = spec.table_filters->filters.begin(); it != spec.table_filters->filters.end(); ++it) {
            if (!it->second || ops_detail::IsTableFilterNoOpOptional(*it->second, 0)) continue;
            if (!ops_detail::IsTableFilterGpuExprSafe(*it->second, 0)) {
                return SetFailOpt(fail_reason, "TableFilter requires CPU fallback");
            }
            const uint32_t phys_col = static_cast<uint32_t>(it->first);
            size_t s1_slot = 0u;
            if (!add_s1(phys_col, s1_slot)) return false;
            S1Filter fs = {phys_col, s1_slot, spec.returned_types[phys_col], it->second.get()};
            auto ref = make_uniq<BoundReferenceExpression>(fs.col_type, fs.s1_slot);
            bool noop = false;
            auto expr = ops_detail::TableFilterToGpuExpression(*fs.filter, *ref, 0, noop);
            if (!noop && !expr) return SetFailOpt(fail_reason, "TableFilterToGpuExpression failed");
            bound_filters.push_back(fs);
            if (!noop && expr) gpu_filter_exprs.push_back(std::move(expr));
        }
    }

    struct MatchedSip { size_t sip_idx, s1_slot; TenzzaDType key_dtype; };
    std::vector<MatchedSip> matched_sips;
    const bool allow_sip = (state.EffectiveExecutionTier() == ExecutionTier::Tier2Spec) &&
                           scan_node.phys_plan.use_sip_bloom;
    if (GetNativeAnalyticalApi().HasHashJoinProbeBloomBitmask() && !state.active_sip_blooms.empty() &&
        allow_sip && state.forced_variant.empty() && scan_node.output_bindings.size() == out_plan.size()) {
        for (size_t si = 0u; si < state.active_sip_blooms.size(); ++si) {
            const ActiveSipBloomBinding &sb = state.active_sip_blooms[si];
            if (sb.applied || !sb.bloom || sb.bloom->device_id != state.device_id) continue;
            for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                if (out_plan[oc].kind != OutPlanKind::PHYSICAL ||
                    PackSipBindingKey(scan_node.output_bindings[oc]) != sb.probe_binding_key) continue;
                TenzzaDType dt = TENZZA_DTYPE_I64;
                if (!TryMapLogicalTypeToBridgeDType(out_plan[oc].type, dt) || dt != sb.key_dtype) continue;
                size_t slot = 0u;
                if (add_s1(out_plan[oc].phys_col, slot)) matched_sips.push_back(MatchedSip{si, slot, dt});
                break;
            }
        }
    }
    for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
        if (out_plan[oc].kind == OutPlanKind::PHYSICAL && !phys_to_s1.count(out_plan[oc].phys_col) &&
            !phys_to_s2.count(out_plan[oc].phys_col)) {
            phys_to_s2[out_plan[oc].phys_col] = s2_cols.size();
            s2_cols.push_back(out_plan[oc].phys_col);
        }
    }

    shared_ptr<TenzzaStorageStatsState> owned_stats;
    TenzzaStorageStatsState *active_stats = CurrentStorageStatsState();
    if (!active_stats) {
        if (auto hs = GetOrCreateTenzzaState(state.exec_ctx.client)) {
            owned_stats = hs->GetOrCreateStorageStatsState(); active_stats = owned_stats.get();
        }
    }
    ScopedStorageStatsContext scoped_stats(active_stats);
    ResetStorageStats();
    SetStorageBackend(StorageBackendKindToName(opened.backend));
    SetStorageIoTransport(IoTransportKindToName(local_tel.transport));
    if (opened.manifest_files_pruned > 0) {
        local_tel.rg_pruned += opened.manifest_files_pruned;
        AddStorageRgPruned(opened.manifest_files_pruned);
    }

    const uint32_t block_count = source->GetBlockCount();
    std::vector<DeviceTable> rg_tables;
    uint64_t zero_col_rows_total = 0ULL;

    auto decode_batch = [&](uint32_t blk, const std::vector<uint32_t> &cols, uint32_t rg_rows,
                            bool has_win, uint32_t wlo, uint32_t whi,
                            std::vector<DeviceColumn> &dec_out, uint64_t &segs_out) -> bool {
        ParquetGpuBatchDecodeStats bstats;
        uint64_t launches = 0ULL;
        const bool ok = DecodeParquetBatchColumnsToGpu(
            state.device_id, &launches, pq_source, blk, cols, spec.returned_types, rg_rows,
            has_win, wlo, whi, gpu_codec_caps, fd_guard, bstats, dec_out, fail_reason);
        if (launches > 0ULL) {
            state.RecordKernelLaunch(launches);
        }
        MergeBatchDecodeStats(bstats, local_tel);
        segs_out = bstats.segs_loaded;
        return ok;
    };

    try {
        for (uint32_t blk = 0u; blk < block_count; ++blk) {
            bool block_pruned = false, have_range = false, have_page_ranges = false;
            uint64_t block_row_start = 0ULL;
            uint32_t block_row_count = 0u, local_rg = blk;
            size_t multi_fi = 0u;
            std::shared_ptr<ParquetDirectAdapter> holder;
            const ParquetDirectAdapter *file_ad =
                ResolveParquetGpuFileAdapter(pq_source, blk, multi_fi, local_rg, holder);
            std::vector<ParquetRowRange> req_ranges;
            for (size_t fi = 0u; fi < bound_filters.size(); ++fi) {
                const S1Filter &bf = bound_filters[fi];
                StorageBlockStats st;
                if (source->GetBlockStats(blk, bf.phys_col, st)) {
                    if (!have_range) { block_row_start = st.row_start; block_row_count = st.row_count; have_range = true; }
                    if (!EvalDirectTableFilterOnBlockStats(*bf.filter, st, bf.col_type)) { block_pruned = true; break; }
                }
                if (!EvalParquetBloomOnTableFilter(pq_source, blk, bf.phys_col, *bf.filter, bf.col_type)) {
                    block_pruned = true; break;
                }
                if (file_ad) {
                    uint32_t fcol = bf.phys_col; bool is_phys = true;
                    if (opened.parquet_multi) {
                        MultiFileColumnMapping m;
                        if (opened.parquet_multi->GetColumnMapping(multi_fi, bf.phys_col, m) &&
                            m.kind == MultiFileColumnSourceKind::PHYSICAL) fcol = m.phys_col_idx;
                        else is_phys = false;
                    }
                    ParquetPagePruneResult pr;
                    if (is_phys && PrunePagesForRowGroup(*file_ad, local_rg, fcol, *bf.filter, bf.col_type, pr) &&
                        pr.used_page_index) {
                        req_ranges = have_page_ranges ? IntersectParquetRowRanges(req_ranges, pr.surviving_row_ranges)
                                                      : pr.surviving_row_ranges;
                        have_page_ranges = true;
                        if (req_ranges.empty()) { block_pruned = true; break; }
                    }
                }
            }
            if (block_pruned) { local_tel.rg_pruned += 1ULL; AddStorageRgPruned(1); continue; }
            if (!have_range && src_col_count > 0u) {
                StorageBlockStats st;
                if (!source->GetBlockStats(blk, 0u, st)) return SetFailOpt(fail_reason, "GetBlockStats failed");
                block_row_start = st.row_start; block_row_count = st.row_count;
            }
            if (block_row_count == 0u) continue;

            bool has_win = false;
            uint32_t win_lo = 0u, win_hi = block_row_count;
            if (have_page_ranges && !req_ranges.empty()) {
                const uint64_t lo = req_ranges.front().row_start;
                const uint64_t hi = std::min<uint64_t>(req_ranges.back().row_end, block_row_count);
                if (lo < hi && (lo > 0ULL || hi < block_row_count)) {
                    has_win = true; win_lo = static_cast<uint32_t>(lo); win_hi = static_cast<uint32_t>(hi);
                }
            }
            const uint32_t active_rows = has_win ? (win_hi - win_lo) : block_row_count;
            const uint64_t active_start = block_row_start + win_lo;
            auto make_synth = [&](const OutColSpec &oc) -> DeviceColumn {
                if (oc.kind == OutPlanKind::ROW_ID) return MakeParquetRowIdColumnOnGpu(active_start, active_rows, state.device_id);
                return (oc.type.InternalType() == PhysicalType::BOOL)
                           ? MakeConstantColumnOnGpu(Value::BOOLEAN(false), oc.type, active_rows, state.device_id)
                           : MakeAllNullColumnOnGpu(oc.type, active_rows, state.device_id);
            };
            if (s1_cols.empty() && s2_cols.empty()) {
                local_tel.rg_loaded += 1ULL; AddStorageRgLoaded(1); local_tel.rows_emitted += active_rows;
                if (out_plan.empty()) { zero_col_rows_total += active_rows; }
                else {
                    DeviceTable tbl; tbl.row_count = active_rows; tbl.device_id = state.device_id;
                    tbl.bindings = scan_node.output_bindings;
                    for (size_t oc = 0u; oc < out_plan.size(); ++oc) tbl.columns.push_back(make_synth(out_plan[oc]));
                    rg_tables.push_back(std::move(tbl));
                }
                continue;
            }

            std::vector<DeviceColumn> s1_dec, s2_dec;
            uint64_t s1_segs = 0ULL, s2_segs = 0ULL, surv = active_rows;
            bool have_sel = false;
            DeviceBuffer d_surv_ids;
            if (!s1_cols.empty()) {
                if (!decode_batch(blk, s1_cols, block_row_count, has_win, win_lo, win_hi, s1_dec, s1_segs)) {
                    return false;
                }
                DeviceTable s1_tbl; s1_tbl.row_count = active_rows; s1_tbl.device_id = state.device_id;
                for (size_t i = 0u; i < s1_dec.size(); ++i) {
                    s1_tbl.columns.push_back(ShareColumn(s1_dec[i]));
                    s1_tbl.bindings.push_back(ColumnBinding(0, i));
                }
                DeviceBuffer mask; bool has_mask = false;
                if (!gpu_filter_exprs.empty()) {
                    DeviceColumn pb = EvaluateConjunctionOnGpu(state, s1_tbl, gpu_filter_exprs, ExprLoweringSite::WHERE_FILTER);
                    mask = PackBoolColumnToBitmaskOnGpu(pb, state.device_id);
                    has_mask = true;
                }
                for (size_t mi = 0u; mi < matched_sips.size(); ++mi) {
                    const MatchedSip &ms = matched_sips[mi];
                    const ActiveSipBloomBinding &sb = state.active_sip_blooms[ms.sip_idx];
                    if (s1_tbl.columns[ms.s1_slot].IsStoreRef()) EnsureFlatOnGpu(s1_tbl.columns[ms.s1_slot], state.device_id);
                    TenzzaColumnView pv = s1_tbl.columns[ms.s1_slot].MakeView();
                    TenzzaTableDesc pd; std::memset(&pd, 0, sizeof(pd));
                    pd.num_cols = 1u; pd.row_count = s1_tbl.row_count; pd.cols = &pv;
                    TenzzaJoinKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.cmp_op = TENZZA_JOIN_CMP_EQ;
                    DeviceBuffer sm(BitmaskWordCount(s1_tbl.row_count) * sizeof(uint64_t), state.device_id);
                    uint64_t ssurv = 0ULL;
                    DispatchJoinProbeBloomBitmask(*sb.bloom, pd, &ks, 1u,
                                                  has_mask ? mask.As<uint64_t>() : nullptr,
                                                  sm.As<uint64_t>(), &ssurv, state.device_id);
                    mask = std::move(sm); has_mask = true;
                }
                if (has_mask) {
                    d_surv_ids.Allocate(std::max<uint64_t>(1ULL, active_rows) * sizeof(int32_t), state.device_id);
                    if (papi.select_nonzero(nullptr, mask.As<uint64_t>(), active_rows,
                                            d_surv_ids.As<uint32_t>(), &surv, state.device_id) != TENZZA_PRIM_OK) {
                        return SetFailOpt(fail_reason, "select_nonzero failed");
                    }
                    have_sel = true;
                }
            }
            if (surv == 0ULL) {
                local_tel.rg_loaded += 1ULL; local_tel.compressed_segs_loaded += s1_segs;
                AddStorageRgLoaded(1); AddStorageCompressedSegsLoaded(static_cast<int64_t>(s1_segs));
                continue;
            }
            if (!s2_cols.empty() &&
                !decode_batch(blk, s2_cols, block_row_count, has_win, win_lo, win_hi, s2_dec, s2_segs)) {
                return false;
            }
            local_tel.rg_loaded += 1ULL;
            local_tel.compressed_segs_loaded += (s1_segs + s2_segs);
            AddStorageRgLoaded(1);
            AddStorageCompressedSegsLoaded(static_cast<int64_t>(s1_segs + s2_segs));
            if (out_plan.empty()) { zero_col_rows_total += surv; local_tel.rows_emitted += surv; continue; }

            DeviceTable rg_tbl; rg_tbl.row_count = active_rows; rg_tbl.device_id = state.device_id;
            rg_tbl.bindings = scan_node.output_bindings;
            for (size_t oc = 0u; oc < out_plan.size(); ++oc) {
                if (out_plan[oc].kind == OutPlanKind::PHYSICAL) {
                    auto it1 = phys_to_s1.find(out_plan[oc].phys_col);
                    rg_tbl.columns.push_back(ShareColumn(
                        (it1 != phys_to_s1.end()) ? s1_dec[it1->second] : s2_dec[phys_to_s2[out_plan[oc].phys_col]]));
                } else {
                    rg_tbl.columns.push_back(make_synth(out_plan[oc]));
                }
            }
            if (have_sel && surv < active_rows) {
                rg_tbl = GatherTable(rg_tbl, d_surv_ids.As<int32_t>(), surv, false, state.device_id);
            }
            local_tel.rows_emitted += rg_tbl.row_count;
            rg_tables.push_back(std::move(rg_tbl));
        }
        if (out_plan.empty()) {
            out_table = DeviceTable(); out_table.row_count = zero_col_rows_total;
            out_table.device_id = state.device_id; out_table.bindings = scan_node.output_bindings;
        } else if (rg_tables.empty()) {
            out_table = ops_detail::MakeEmptyTableFromSchema(out_types, scan_node.output_bindings, state.device_id);
        } else if (rg_tables.size() == 1u) {
            out_table = std::move(rg_tables[0]); out_table.bindings = scan_node.output_bindings;
        } else {
            out_table = ConcatDeviceTablesOnGpu(state, rg_tables, out_types, scan_node.output_bindings);
        }
    } catch (const InterruptException &) { throw; }
    catch (const GpuVramBudgetExceeded &) { throw; }
    catch (const OutOfMemoryException &) { throw; }
    catch (const std::exception &ex) {
        return SetFailOpt(fail_reason, std::string("GPU-resident scan fallback: ") + ex.what());
    }
    if (telemetry_out != nullptr) *telemetry_out = local_tel;
    for (size_t mi = 0u; mi < matched_sips.size(); ++mi) {
        state.active_sip_blooms[matched_sips[mi].sip_idx].applied = true;
    }
    state.stats.storage_backend = local_tel.backend;
    state.RecordVariant("scan.compressed_fixed", "point_select_fixed");
    return true;
}

} // namespace tenzza
} // namespace duckdb
