// SPDX-License-Identifier: Apache-2.0
// Resident GPU Filtered Point-Lookup and Filtered Top-N Dispatchers (strict -std=c++11).
#include "runtime/legacy_scans/gpu_filtered_topn_grouped_scan_internal.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

// ============================================================================
// Entry Point 1: TryGpuPointSelect (Selective Point Lookup)
// ============================================================================
bool TryGpuPointSelect(ExecutionContext &ctx, const NativePlan &plan,
                                   TqexExecutionSourceStateShared &state, DataChunk &out) {
    if (plan.kind != NativePlanKind::FILTERED_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" || !plan.scan->projection_ids.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.string_filters.empty() || !plan.string_transforms.empty() || plan.string_case ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        plan.fused_expression_program || plan.filtered_output_sources.empty() ||
        plan.filtered_output_sources.size() != plan.types.size()) {
        return false;
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store =
        plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
    if (!store || !store->res_point_select_i64 || !TqexGpuStoreEnabled()) return false;

    const NativeScanSpec &scan = *plan.scan;
    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) return false;
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;

    const uint64_t total_rows = TqexGetTableTotalRows(ctx.client, dt);
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, false, 1u, pset)) return false;
    if (pset.has_nonempty_str || pset.has_like || pset.fixed_preds.size() != 1u) return false;
    const GpuFiltTopNPredItem &pred = pset.fixed_preds[0];
    if (pred.op != tqex_gpu_store::RP_EQ) return false;

    // Validate all output projections upfront
    bool all_output_is_filter_col = true;
    for (idx_t c = 0; c < plan.filtered_output_sources.size(); ++c) {
        const idx_t src = plan.filtered_output_sources[c];
        if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
            scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
            return false;
        }
        if (src != pred.scan_slot) all_output_is_filter_col = false;
    }

    const StorageIndex filter_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pred.scan_slot]);
    const uint32_t filter_cidx = static_cast<uint32_t>(filter_si.GetPrimaryIndex());
    const uint64_t th = TqexGpuTableHash(dt);

    // Zero-pin RowGroup ZoneMap pruning before loading any column blocks.
    tqex_gpu_store::ResFixedPred rp;
    std::memset(&rp, 0, sizeof(rp));
    rp.col_idx = filter_cidx;
    rp.op = pred.op;
    rp.in_count = pred.in_count;
    rp.vals[0] = pred.vals[0];

    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    bool pruned_ok = false;
    tqex::RgFilterPred rgp;
    if (tqex::RowGroupPruner::FromResFixedPred(rp, scan.output_types[pred.scan_slot], rgp)) {
        std::vector<tqex::RgFilterPred> rg_preds;
        rg_preds.push_back(rgp);
        pruned_ok = tqex::RowGroupPruner::PruneRowGroups(ctx.client, dt, rg_preds, rg_view, pr);
    }
    if (pruned_ok) {
        if (pr.pruned_rgs > 0u) {
            tqex::AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));
        }
        if (pr.surviving.empty()) {
            out.SetCardinality(0);
            return true;
        }
    }

    const bool full_resident = GpuFiltTopNIsFullFixedResident(store, th, total_rows, filter_cidx);
    plan.aggregate_backend.Wait();

    std::vector<uint32_t> row_ids(static_cast<size_t>(STANDARD_VECTOR_SIZE), 0u);
    uint32_t match_cnt = 0u;
    bool sparse_done = false;

    // Sparse-RG path when ZoneMap/Bloom64 pruned RowGroups and full column is not yet resident.
    // Above ~128 surviving RGs (or > 50% surviving rows), full-column double-buffered compressed
    // streaming beats O(num_rgs) per-RG sparse uploads and warms the full column in VRAM.
    const bool use_sparse_point =
        !full_resident && pruned_ok && pr.pruned_rgs > 0u && !pr.surviving.empty() &&
        ((pr.surviving_rows * 2ULL <= pr.total_rows && pr.surviving.size() <= 128u) ||
         pr.surviving.size() <= 16u) &&
        store->res_sparse_filtered_topn != nullptr;

    if (use_sparse_point) {
        if (EnsureGpuSparseRgFixed(ctx.client, rg_view, th, total_rows, filter_si,
                                   scan.output_types[pred.scan_slot], pr.surviving, store)) {
            static const uint32_t kFastPass1Window = 64u;
            static const uint32_t kSparsePointWindow = 1024u;
            static const size_t kSparseChunkRgs = 64u;
            tqex_gpu_store::ResFilteredTopNSpec sp_spec;
            std::memset(&sp_spec, 0, sizeof(sp_spec));
            sp_spec.table_hash = th;
            sp_spec.row_count = total_rows;
            sp_spec.like_col_idx = tqex_gpu_store::kNoCol;
            sp_spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
            sp_spec.num_preds = 1u;
            sp_spec.preds[0] = rp;
            sp_spec.num_order_keys = 1u;
            sp_spec.order_col_idx[0] = filter_cidx;
            sp_spec.order_is_str[0] = 0;
            sp_spec.order_desc[0] = 0;
            sp_spec.window = kFastPass1Window;

            std::vector<uint32_t> rg_ids;
            GpuFiltTopNExtractRgIds(pr.surviving, rg_ids);
            uint32_t sp_cnt = 0u;
            const int sp_rc = store->res_sparse_filtered_topn(
                &sp_spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()), row_ids.data(),
                &sp_cnt, tqex_gpu_store::kNoCol, nullptr, nullptr);
            if (GpuFiltTopNTraceEnabled()) {
                std::fprintf(stderr,
                             "TQEX_RES_FILTERED_TOPN_TRACE op=point_select_sparse_p1 rc=%d "
                             "matches=%u surv_rgs=%llu pruned_rgs=%u\n",
                             sp_rc, static_cast<unsigned>(sp_cnt),
                             static_cast<unsigned long long>(pr.surviving.size()),
                             static_cast<unsigned>(pr.pruned_rgs));
            }
            if (sp_rc == 0 && sp_cnt < kFastPass1Window) {
                match_cnt = sp_cnt;
                sparse_done = true;
            } else {
                // Tier 2: exact chunked sparse scan across surviving RGs (avoids both 100+ MiB
                // scratch OOM on wide surviving sets and loading pruned RGs on 64..2048 matches).
                std::vector<uint32_t> accum_rids;
                accum_rids.reserve(static_cast<size_t>(STANDARD_VECTOR_SIZE));
                std::vector<uint32_t> chunk_buf(static_cast<size_t>(kSparsePointWindow), 0u);
                bool chunk_ok = true;
                bool exceeded_vector_cap = false;

                auto scan_single_rg_tzdb_eq = [&](uint32_t rg_idx) -> bool {
                    if (!rg_view.IsTzdb()) {
                        return false;
                    }
                    const TzdbTableHandle &tz = *rg_view.Tzdb();
                    if (filter_cidx >= tz.num_cols() || rg_idx >= tz.rg_count()) {
                        return false;
                    }
                    const TzdbColSchema &sc = tz.col_schema(filter_cidx);
                    const uint32_t eb = sc.type_width;
                    const uint32_t rcnt = tz.row_count(rg_idx);
                    const uint64_t rstart = tz.row_start(rg_idx);
                    if (eb != 1u && eb != 2u && eb != 4u && eb != 8u) {
                        return false;
                    }
                    std::vector<uint8_t> vals(static_cast<size_t>(rcnt) * eb, 0u);
                    std::vector<uint64_t> vbits((rcnt + 63u) / 64u, 0ULL);
                    std::string derr;
                    if (!tz.DecodeFixedRgCpu(filter_cidx, rg_idx, vals.data(),
                                             vbits.empty() ? nullptr : vbits.data(), derr)) {
                        return false;
                    }
                    const bool is_signed = IsTzdbFixedSigned(sc.logical_type);
                    const int64_t target = pred.vals[0];
                    for (uint32_t r = 0u; r < rcnt; ++r) {
                        if (!vbits.empty() && ((vbits[r >> 6u] >> (r & 63u)) & 1ULL) == 0ULL) {
                            continue;
                        }
                        bool eq = false;
                        const uint8_t *p = vals.data() + static_cast<size_t>(r) * eb;
                        if (eb == 1u) {
                            if (is_signed) {
                                int8_t v = 0;
                                std::memcpy(&v, p, 1u);
                                eq = (static_cast<int64_t>(v) == target);
                            } else {
                                eq = (static_cast<int64_t>(p[0]) == target);
                            }
                        } else if (eb == 2u) {
                            if (is_signed) {
                                int16_t v = 0;
                                std::memcpy(&v, p, 2u);
                                eq = (static_cast<int64_t>(v) == target);
                            } else {
                                uint16_t v = 0;
                                std::memcpy(&v, p, 2u);
                                eq = (static_cast<int64_t>(v) == target);
                            }
                        } else if (eb == 4u) {
                            if (is_signed) {
                                int32_t v = 0;
                                std::memcpy(&v, p, 4u);
                                eq = (static_cast<int64_t>(v) == target);
                            } else {
                                uint32_t v = 0;
                                std::memcpy(&v, p, 4u);
                                eq = (static_cast<int64_t>(v) == target);
                            }
                        } else {
                            if (is_signed) {
                                int64_t v = 0;
                                std::memcpy(&v, p, 8u);
                                eq = (v == target);
                            } else if (target >= 0LL) {
                                uint64_t v = 0;
                                std::memcpy(&v, p, 8u);
                                eq = (v == static_cast<uint64_t>(target));
                            }
                        }
                        if (eq) {
                            if (accum_rids.size() >= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
                                exceeded_vector_cap = true;
                                return true;
                            }
                            accum_rids.push_back(static_cast<uint32_t>(rstart + r));
                        }
                    }
                    return true;
                };

                // Worklist stack of [begin, end) ranges in rg_ids processed left-to-right.
                std::vector<std::pair<size_t, size_t>> work;
                for (size_t off = rg_ids.size(); off > 0u;) {
                    const size_t lo = (off > kSparseChunkRgs) ? (off - kSparseChunkRgs) : 0u;
                    work.push_back(std::make_pair(lo, off));
                    off = lo;
                }
                sp_spec.window = kSparsePointWindow;
                while (!work.empty() && chunk_ok && !exceeded_vector_cap) {
                    const std::pair<size_t, size_t> rng = work.back();
                    work.pop_back();
                    const size_t cnt_rgs = rng.second - rng.first;
                    uint32_t bcnt = 0u;
                    const int brc = store->res_sparse_filtered_topn(
                        &sp_spec, rg_ids.data() + rng.first, static_cast<uint32_t>(cnt_rgs),
                        chunk_buf.data(), &bcnt, tqex_gpu_store::kNoCol, nullptr, nullptr);
                    if (brc != 0) {
                        if (cnt_rgs > 1u) {
                            const size_t mid = rng.first + cnt_rgs / 2u;
                            work.push_back(std::make_pair(mid, rng.second));
                            work.push_back(std::make_pair(rng.first, mid));
                        } else if (!scan_single_rg_tzdb_eq(rg_ids[rng.first])) {
                            chunk_ok = false;
                        }
                        continue;
                    }
                    if (bcnt >= kSparsePointWindow) {
                        if (cnt_rgs > 1u) {
                            const size_t mid = rng.first + cnt_rgs / 2u;
                            work.push_back(std::make_pair(mid, rng.second));
                            work.push_back(std::make_pair(rng.first, mid));
                        } else if (!scan_single_rg_tzdb_eq(rg_ids[rng.first])) {
                            chunk_ok = false;
                        }
                        continue;
                    }
                    if (accum_rids.size() + static_cast<size_t>(bcnt) >
                        static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
                        exceeded_vector_cap = true;
                        break;
                    }
                    accum_rids.insert(accum_rids.end(), chunk_buf.begin(),
                                      chunk_buf.begin() + static_cast<std::ptrdiff_t>(bcnt));
                }

                if (exceeded_vector_cap) {
                    // > STANDARD_VECTOR_SIZE matches: TryGpuPointSelect only emits one vector, so
                    // return false immediately without wastefully loading all pruned RGs into VRAM!
                    return false;
                }
                if (chunk_ok) {
                    std::sort(accum_rids.begin(), accum_rids.end());
                    match_cnt = static_cast<uint32_t>(accum_rids.size());
                    if (match_cnt > 0u) {
                        std::memcpy(row_ids.data(), accum_rids.data(),
                                    static_cast<size_t>(match_cnt) * sizeof(uint32_t));
                    }
                    sparse_done = true;
                    if (GpuFiltTopNTraceEnabled()) {
                        std::fprintf(stderr,
                                     "TQEX_RES_FILTERED_TOPN_TRACE op=point_select_sparse_t2 "
                                     "matches=%u surv_rgs=%llu pruned_rgs=%u\n",
                                     static_cast<unsigned>(match_cnt),
                                     static_cast<unsigned long long>(pr.surviving.size()),
                                     static_cast<unsigned>(pr.pruned_rgs));
                    }
                }
            }
        }
    }

    if (!sparse_done) {
        if (!EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows, filter_si,
                                      scan.output_types[pred.scan_slot], store)) {
            return false;
        }
        const int rc = store->res_point_select_i64(
            th, total_rows, filter_cidx, pred.vals[0],
            static_cast<uint32_t>(STANDARD_VECTOR_SIZE), row_ids.data(), &match_cnt);
        if (GpuFiltTopNTraceEnabled()) {
            std::fprintf(stderr, "TQEX_RES_FILTERED_TOPN_TRACE op=point_select rc=%d matches=%u\n",
                         rc, static_cast<unsigned>(match_cnt));
        }
        if (rc != 0) return false;
    }

    if (match_cnt == 0u) {
        out.SetCardinality(0);
        return true;
    }

    if (all_output_is_filter_col) {
        out.SetCardinality(match_cnt);
        for (idx_t c = 0; c < plan.filtered_output_sources.size(); ++c) {
            const Value v = GpuFiltTopNFixedValue(plan.types[c], pred.vals[0]);
            for (uint32_t r = 0u; r < match_cnt; ++r) {
                out.SetValue(c, r, v);
            }
        }
        return true;
    }

    vector<StorageIndex> storage_cols;
    storage_cols.reserve(plan.filtered_output_sources.size());
    for (idx_t c = 0; c < plan.filtered_output_sources.size(); ++c) {
        storage_cols.push_back(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.filtered_output_sources[c]]));
    }
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx.client, dt)) {
        std::vector<uint64_t> match_rids(static_cast<size_t>(match_cnt));
        for (uint32_t i = 0u; i < match_cnt; ++i) {
            match_rids[i] = static_cast<uint64_t>(row_ids[i]);
        }
        std::vector<uint32_t> col_ids(storage_cols.size());
        for (size_t c = 0; c < storage_cols.size(); ++c) {
            col_ids[c] = static_cast<uint32_t>(storage_cols[c].GetPrimaryIndex());
        }
        std::string err;
        if (!TqexFetchTzdbRowsFast(ctx.client, *tz, match_rids, col_ids, plan.types, out, err) ||
            out.size() != match_cnt) {
            throw InternalException("resident GPU point select tzdb fetch failed: %s", err.c_str());
        }
        return true;
    }
    DataChunk fetched;
    fetched.Initialize(ctx.client, plan.types);
    {
        Vector rowid_vec(LogicalType::ROW_TYPE, match_cnt);
        row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
        for (uint32_t i = 0u; i < match_cnt; ++i) rdata[i] = static_cast<row_t>(row_ids[i]);
        auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
        ColumnFetchState fetch_state;
        dt.GetStorage().Fetch(tx, fetched, storage_cols, rowid_vec, match_cnt, fetch_state);
        if (fetched.size() != match_cnt) {
            throw InternalException("resident GPU point select rowid was not visible in query transaction");
        }
    }
    for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
        VectorOperations::Copy(fetched.data[col], out.data[col], match_cnt, 0, 0);
    }
    out.SetCardinality(match_cnt);
    return true;
}

// ============================================================================
// Entry Point 2: TryGpuFilteredTopN (Filtered ORDER BY LIMIT)
// ============================================================================
bool TryGpuFilteredTopN(ExecutionContext &ctx, const NativePlan &plan,
                                    TqexExecutionSourceStateShared &state, DataChunk &out) {
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" || !plan.scan->projection_ids.empty() ||
        state.resident_cache_hit || state.resident_cache_build ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        plan.fused_expression_program || !plan.string_transforms.empty() || plan.string_case ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2u ||
        plan.ordered_limit < 0 || plan.ordered_offset < 0 || plan.types.empty()) {
        return false;
    }

    if (plan.ordered_limit == 0) {
        out.SetCardinality(0);
        return true;
    }
    if (plan.ordered_offset > 1024 || plan.ordered_limit > 1024 - plan.ordered_offset) {
        return false;
    }
    const uint32_t window = static_cast<uint32_t>(plan.ordered_limit + plan.ordered_offset);
    if (window == 0u || window > 1024u) return false;

    const tqex_gpu_store::GpuColumnStoreAPI *store =
        plan.aggregate_backend.Metadata()->GpuColumnStoreAPI();
    if (!store || !store->res_filtered_topn || !TqexGpuStoreEnabled()) return false;

    const NativeScanSpec &scan = *plan.scan;
    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) return false;
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) return false;

    const uint64_t total_rows = TqexGetTableTotalRows(ctx.client, dt);
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    // Validate ORDER BY keys (1..2 keys, NULLS LAST, fixed or binary VARCHAR)
    for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
        const NativeOrderedSortKeySpec &key = plan.ordered_sort_keys[k];
        if (key.null_order != 0 || (key.order_type != 0 && key.order_type != 1) ||
            key.source_index >= scan.output_types.size() ||
            key.source_index >= scan.column_ids.size() ||
            scan.column_ids[key.source_index].IsVirtualColumn() ||
            scan.output_types[key.source_index] != key.type) {
            return false;
        }
        const bool is_str = (key.type.id() == LogicalTypeId::VARCHAR &&
                             StringType::GetCollation(key.type).empty());
        if (!is_str && !GpuFiltTopNIsFixedType(key.type)) return false;
    }

    GpuFiltTopNPredSet pset;
    if (!GpuFiltTopNExtractAllPredicates(plan, true, 4u, pset)) return false;

    // Validate output projection & check single-VARCHAR direct VRAM emission
    bool direct_single_str = false;
    StorageIndex emit_str_si;
    if (plan.ordered_late_materialized) {
        if (!plan.ordered_fetch_scan || !plan.ordered_fetch_scan->bind_data ||
            plan.ordered_fetch_output_sources.size() != plan.types.size()) {
            return false;
        }
        auto &ftable = plan.ordered_fetch_scan->bind_data->Cast<TableScanBindData>().table;
        if (!ftable.IsDuckTable() ||
            &ftable.Cast<DuckTableEntry>().GetStorage() != &dt.GetStorage()) {
            return false;
        }
        for (idx_t c = 0; c < plan.ordered_fetch_output_sources.size(); ++c) {
            const idx_t src = plan.ordered_fetch_output_sources[c];
            if (src >= plan.ordered_fetch_scan->column_ids.size() ||
                src >= plan.ordered_fetch_scan->output_types.size() ||
                plan.ordered_fetch_scan->column_ids[src].IsVirtualColumn() ||
                plan.ordered_fetch_scan->output_types[src] != plan.types[c]) {
                return false;
            }
        }
        if (plan.types.size() == 1u && plan.types[0].id() == LogicalTypeId::VARCHAR &&
            StringType::GetCollation(plan.types[0]).empty()) {
            const idx_t src = plan.ordered_fetch_output_sources[0];
            emit_str_si = ResolveLateFetchStorageIndex(dt, plan.ordered_fetch_scan->column_ids[src]);
            direct_single_str = true;
        }
    } else {
        if (plan.ordered_output_sources.size() != plan.types.size()) return false;
        for (idx_t c = 0; c < plan.ordered_output_sources.size(); ++c) {
            const idx_t src = plan.ordered_output_sources[c];
            if (src >= scan.column_ids.size() || src >= scan.output_types.size() ||
                scan.column_ids[src].IsVirtualColumn() || scan.output_types[src] != plan.types[c]) {
                return false;
            }
        }
        if (plan.types.size() == 1u && plan.types[0].id() == LogicalTypeId::VARCHAR &&
            StringType::GetCollation(plan.types[0]).empty()) {
            const idx_t src = plan.ordered_output_sources[0];
            emit_str_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[src]);
            direct_single_str = true;
        }
    }

    // Resolve all storage indices upfront and populate spec before any I/O.
    const uint64_t th = TqexGpuTableHash(dt);
    tqex_gpu_store::ResFilteredTopNSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.table_hash = th;
    spec.row_count = total_rows;
    spec.like_col_idx = tqex_gpu_store::kNoCol;
    spec.nonempty_str_col_idx = tqex_gpu_store::kNoCol;
    spec.num_preds = static_cast<uint32_t>(pset.fixed_preds.size());
    spec.num_order_keys = static_cast<uint32_t>(plan.ordered_sort_keys.size());
    spec.window = window;

    StorageIndex like_si;
    StorageIndex ne_si;
    StorageIndex pred_si[4];
    StorageIndex ord_si[2];

    if (pset.has_like) {
        like_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.like_slot]);
        spec.like_col_idx = static_cast<uint32_t>(like_si.GetPrimaryIndex());
        spec.like_lit = pset.like_lit.empty() ? nullptr : pset.like_lit.data();
        spec.like_len = static_cast<uint32_t>(pset.like_lit.size());
        spec.like_negate = pset.like_negate;
    }
    if (pset.has_nonempty_str) {
        ne_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[pset.nonempty_str_slot]);
        spec.nonempty_str_col_idx = static_cast<uint32_t>(ne_si.GetPrimaryIndex());
    }
    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        const GpuFiltTopNPredItem &pr_item = pset.fixed_preds[p];
        pred_si[p] = ResolveLateFetchStorageIndex(dt, scan.column_ids[pr_item.scan_slot]);
        spec.preds[p].col_idx = static_cast<uint32_t>(pred_si[p].GetPrimaryIndex());
        spec.preds[p].op = pr_item.op;
        spec.preds[p].in_count = pr_item.in_count;
        for (int k = 0; k < 8; ++k) spec.preds[p].vals[k] = pr_item.vals[k];
    }
    for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
        const NativeOrderedSortKeySpec &key = plan.ordered_sort_keys[k];
        ord_si[k] = ResolveLateFetchStorageIndex(dt, scan.column_ids[key.source_index]);
        const bool is_str = (key.type.id() == LogicalTypeId::VARCHAR);
        spec.order_col_idx[k] = static_cast<uint32_t>(ord_si[k].GetPrimaryIndex());
        spec.order_is_str[k] = is_str ? 1 : 0;
        spec.order_desc[k] = key.order_type ? 1 : 0;
    }
    const uint32_t emit_col_idx = direct_single_str
                                      ? static_cast<uint32_t>(emit_str_si.GetPrimaryIndex())
                                      : tqex_gpu_store::kNoCol;

    // Zero-pin RowGroup ZoneMap pruning on fixed predicates and string metadata.
    std::vector<tqex::RgFilterPred> rg_preds;
    rg_preds.reserve(pset.fixed_preds.size());
    for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
        tqex::RgFilterPred rgp;
        if (tqex::RowGroupPruner::FromResFixedPred(
                spec.preds[p], scan.output_types[pset.fixed_preds[p].scan_slot], rgp)) {
            rg_preds.push_back(rgp);
        }
    }
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    const bool pruned_ok = tqex::RowGroupPruner::PruneRowGroups(ctx.client, dt, rg_preds, rg_view, pr);
    if (pruned_ok) {
        uint32_t total_pruned = pr.pruned_rgs;
        if (pset.has_nonempty_str && !pr.surviving.empty()) {
            uint32_t ne_pruned = 0u;
            GpuFiltTopNPruneByStringStats(rg_view, ne_si.GetPrimaryIndex(),
                                          true, 0u, false, pr.surviving, pr.surviving_rows,
                                          ne_pruned);
            total_pruned += ne_pruned;
        }
        if (pset.has_like && !pr.surviving.empty()) {
            uint32_t lk_pruned = 0u;
            const uint32_t min_len =
                (pset.like_negate == 0) ? static_cast<uint32_t>(pset.like_lit.size()) : 0u;
            GpuFiltTopNPruneByStringStats(rg_view, like_si.GetPrimaryIndex(),
                                          false, min_len, pset.like_negate != 0, pr.surviving,
                                          pr.surviving_rows, lk_pruned);
            total_pruned += lk_pruned;
        }
        pr.pruned_rgs = total_pruned;
        if (total_pruned > 0u) {
            tqex::AddStorageRgPruned(static_cast<int64_t>(total_pruned));
        }
        if (pr.surviving.empty()) {
            out.SetCardinality(0);
            return true;
        }
    }

    // Check whether every required column is already resident in the full GPU column store.
    bool all_full_resident = true;
    for (size_t p = 0; p < pset.fixed_preds.size() && all_full_resident; ++p) {
        if (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.preds[p].col_idx)) {
            all_full_resident = false;
        }
    }
    for (size_t k = 0; k < plan.ordered_sort_keys.size() && all_full_resident; ++k) {
        if (spec.order_is_str[k]) {
            if (!GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.order_col_idx[k])) {
                all_full_resident = false;
            }
        } else {
            if (!GpuFiltTopNIsFullFixedResident(store, th, total_rows, spec.order_col_idx[k])) {
                all_full_resident = false;
            }
        }
    }
    if (all_full_resident && pset.has_like &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.like_col_idx)) {
        all_full_resident = false;
    }
    if (all_full_resident && pset.has_nonempty_str &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, spec.nonempty_str_col_idx)) {
        all_full_resident = false;
    }
    if (all_full_resident && direct_single_str &&
        !GpuFiltTopNIsFullStrResident(store, th, total_rows, emit_col_idx)) {
        all_full_resident = false;
    }

    plan.aggregate_backend.Wait();

    struct ResTopNStrRow {
        string text;
        bool is_null;
        ResTopNStrRow() : is_null(false) {}
    };
    std::vector<ResTopNStrRow> emitted_strs;
    auto str_cb = [](void *u, uint32_t, const uint8_t *bytes, uint32_t len, int32_t is_null) -> int {
        std::vector<ResTopNStrRow> &vec = *static_cast<std::vector<ResTopNStrRow> *>(u);
        ResTopNStrRow row;
        row.is_null = (is_null != 0);
        if (!row.is_null && bytes && len > 0u) {
            row.text.assign(reinterpret_cast<const char *>(bytes), len);
        }
        vec.push_back(std::move(row));
        return 0;
    };

    std::vector<uint32_t> row_ids(static_cast<size_t>(window), 0u);
    uint32_t got_count = 0u;
    bool executed_sparse = false;
    bool use_direct_emitted_strs = false;

    // Helper: load non-full-resident columns for a specific RG slice into GpuSparseRgCache.
    // Loads multiple distinct non-resident columns concurrently on multi-RG batches and ensures
    // at least one anchor column is present in sparse_rgs so ResolveRgBounds succeeds.
    auto load_sparse_topn_slice = [&](const std::vector<tqex::RowGroupInfo> &rg_slice,
                                      bool load_emit_str) -> bool {
        struct SparseLoadTask {
            bool is_str;
            StorageIndex si;
            LogicalType lt;
        };
        std::vector<SparseLoadTask> tasks;
        std::unordered_set<uint32_t> seen_fixed;
        std::unordered_set<uint32_t> seen_str;

        auto enqueue_f = [&](StorageIndex si, const LogicalType &lt) {
            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
            if (!seen_fixed.insert(cidx).second) return;
            if (GpuFiltTopNIsFullFixedResident(store, th, total_rows, cidx)) return;
            SparseLoadTask t;
            t.is_str = false;
            t.si = si;
            t.lt = lt;
            tasks.push_back(t);
        };
        auto enqueue_s = [&](StorageIndex si) {
            const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
            if (!seen_str.insert(cidx).second) return;
            if (GpuFiltTopNIsFullStrResident(store, th, total_rows, cidx)) return;
            SparseLoadTask t;
            t.is_str = true;
            t.si = si;
            t.lt = LogicalType::VARCHAR;
            tasks.push_back(t);
        };

        for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
            enqueue_f(pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot]);
        }
        for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
            if (spec.order_is_str[k]) {
                enqueue_s(ord_si[k]);
            } else {
                enqueue_f(ord_si[k], plan.ordered_sort_keys[k].type);
            }
        }
        if (pset.has_nonempty_str) enqueue_s(ne_si);
        if (pset.has_like) enqueue_s(like_si);
        if (load_emit_str && direct_single_str) enqueue_s(emit_str_si);

        if (tasks.empty()) {
            SparseLoadTask anchor;
            anchor.is_str = (spec.order_is_str[0] != 0);
            anchor.si = ord_si[0];
            anchor.lt = anchor.is_str ? LogicalType::VARCHAR : plan.ordered_sort_keys[0].type;
            tasks.push_back(anchor);
        }

        auto run_task = [&](const SparseLoadTask &t) -> bool {
            if (t.is_str) {
                return EnsureGpuSparseRgVarchar(ctx.client, rg_view, th, total_rows, t.si,
                                                rg_slice, store);
            }
            return EnsureGpuSparseRgFixed(ctx.client, rg_view, th, total_rows, t.si, t.lt,
                                          rg_slice, store);
        };

        if (tasks.size() >= 2u && rg_slice.size() >= 4u) {
            std::atomic<bool> failed(false);
            tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
            std::vector<std::thread> threads;
            threads.reserve(tasks.size() - 1u);
            for (size_t i = 1u; i < tasks.size(); ++i) {
                threads.emplace_back([&, i]() {
                    tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
                    if (!run_task(tasks[i])) {
                        failed.store(true, std::memory_order_release);
                    }
                });
            }
            if (!run_task(tasks[0])) {
                failed.store(true, std::memory_order_release);
            }
            for (size_t i = 0u; i < threads.size(); ++i) {
                threads[i].join();
            }
            return !failed.load(std::memory_order_acquire);
        }

        for (size_t i = 0u; i < tasks.size(); ++i) {
            if (!run_task(tasks[i])) {
                return false;
            }
        }
        return true;
    };

    // Path A: Fixed/temporal primary ORDER BY -> Top-K ZoneMap-ordered progressive sparse-RG scan!
    if (spec.order_is_str[0] == 0 && !all_full_resident && pruned_ok &&
        store->res_sparse_filtered_topn != nullptr) {
        const bool ord0_desc = (plan.ordered_sort_keys[0].order_type != 0);
        const bool ord0_nulls_first = (plan.ordered_sort_keys[0].null_order != 0);
        if (tqex::RowGroupPruner::OrderRowGroupsForTopKView(
                rg_view, ord_si[0].GetPrimaryIndex(),
                plan.ordered_sort_keys[0].type, ord0_desc, ord0_nulls_first, pr.surviving)) {
            std::vector<tqex::RowGroupInfo> carry_rgs;
            std::vector<tqex::RowGroupInfo> active_rgs;
            std::vector<uint32_t> active_rg_ids;
            size_t loaded_end = 0u;
            size_t upper_bound_end = pr.surviving.size();

            // Check whether a leading prefix of pr.surviving is ALREADY resident in
            // GpuSparseRgCache for all required non-full-resident columns (order keys + predicates).
            // On Cold (cached_prefix_len == 0), start at batch_sz = 1 for minimal I/O; on Hot,
            // process the entire resident prefix in ONE single res_sparse_filtered_topn call!
            size_t cached_prefix_len = 0u;
            if (store->has_sparse_rg != nullptr) {
                struct SparseReqCol {
                    uint32_t cidx;
                    int32_t layout;
                };
                std::vector<SparseReqCol> req_cols;
                std::unordered_set<uint32_t> req_seen;
                auto add_req_fixed = [&](uint32_t cidx) {
                    if (!req_seen.insert(cidx).second) return;
                    if (GpuFiltTopNIsFullFixedResident(store, th, total_rows, cidx)) return;
                    SparseReqCol rc_item;
                    rc_item.cidx = cidx;
                    rc_item.layout = tqex_gpu_store::COL_FIXED_COMP;
                    req_cols.push_back(rc_item);
                };
                auto add_req_str = [&](uint32_t cidx) {
                    if (!req_seen.insert(cidx).second) return;
                    if (GpuFiltTopNIsFullStrResident(store, th, total_rows, cidx)) return;
                    SparseReqCol rc_item;
                    rc_item.cidx = cidx;
                    rc_item.layout = tqex_gpu_store::COL_VARCHAR_NATIVE_COMP;
                    req_cols.push_back(rc_item);
                };
                for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
                    add_req_fixed(spec.preds[p].col_idx);
                }
                for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
                    if (spec.order_is_str[k]) {
                        add_req_str(spec.order_col_idx[k]);
                    } else {
                        add_req_fixed(spec.order_col_idx[k]);
                    }
                }
                if (pset.has_nonempty_str) add_req_str(spec.nonempty_str_col_idx);
                if (pset.has_like) add_req_str(spec.like_col_idx);
                if (req_cols.empty()) {
                    SparseReqCol anchor;
                    anchor.cidx = spec.order_col_idx[0];
                    anchor.layout = tqex_gpu_store::COL_FIXED_COMP;
                    req_cols.push_back(anchor);
                }

                for (size_t i = 0; i < upper_bound_end; ++i) {
                    const uint32_t rg_idx = pr.surviving[i].rg_idx;
                    bool all_cached = true;
                    for (size_t c = 0; c < req_cols.size(); ++c) {
                        if (store->has_sparse_rg(th, total_rows, req_cols[c].cidx, rg_idx) !=
                            req_cols[c].layout) {
                            all_cached = false;
                            break;
                        }
                    }
                    if (!all_cached) {
                        break;
                    }
                    ++cached_prefix_len;
                }
            }

            bool first_cached_batch = (cached_prefix_len > 0u);
            size_t init_cold_batch = 1u;
            if (!first_cached_batch && upper_bound_end >= 16u) {
                // On large multi-RG tables, count leading RGs whose sort-key ZoneMaps overlap RG 0
                // (up to 8): disjoint/sorted tables stay at batch_sz = 1, while overlapping
                // partitions skip tiny 1/2-RG cold rounds without hurting small-table RG pruning.
                const tqex::RowGroupInfo &rg0 = pr.surviving[0];
                const size_t probe_lim = std::min<size_t>(upper_bound_end, 8u);
                size_t overlap_cnt = 1u;
                for (size_t i = 1u; i < probe_lim; ++i) {
                    const tqex::RowGroupInfo &rgi = pr.surviving[i];
                    const bool overlaps =
                        !rg0.has_order_minmax || !rgi.has_order_minmax ||
                        (ord0_desc ? (rgi.order_max >= rg0.order_min)
                                   : (rgi.order_min <= rg0.order_max));
                    if (!overlaps) {
                        break;
                    }
                    ++overlap_cnt;
                }
                init_cold_batch = overlap_cnt;
            }
            size_t batch_sz = first_cached_batch ? cached_prefix_len : init_cold_batch;
            bool prog_ok = true;

            while (loaded_end < upper_bound_end) {
                const size_t remaining = upper_bound_end - loaded_end;
                const size_t eff_batch =
                    (!first_cached_batch && loaded_end > 0u && batch_sz >= 8u &&
                     remaining <= 96u && remaining <= batch_sz + (batch_sz >> 1u))
                        ? remaining
                        : batch_sz;
                const size_t next_end = std::min<size_t>(upper_bound_end, loaded_end + eff_batch);
                std::vector<tqex::RowGroupInfo> batch_slice(
                    pr.surviving.begin() + static_cast<std::ptrdiff_t>(loaded_end),
                    pr.surviving.begin() + static_cast<std::ptrdiff_t>(next_end));

                if (!load_sparse_topn_slice(batch_slice, false)) {
                    prog_ok = false;
                    break;
                }

                active_rgs = carry_rgs;
                std::unordered_set<uint32_t> active_seen;
                active_seen.reserve(active_rgs.size() + batch_slice.size());
                for (size_t i = 0; i < active_rgs.size(); ++i) {
                    active_seen.insert(active_rgs[i].rg_idx);
                }
                for (size_t i = 0; i < batch_slice.size(); ++i) {
                    if (active_seen.insert(batch_slice[i].rg_idx).second) {
                        active_rgs.push_back(batch_slice[i]);
                    }
                }
                GpuFiltTopNExtractRgIds(active_rgs, active_rg_ids);

                got_count = 0u;
                const int sp_rc = store->res_sparse_filtered_topn(
                    &spec, active_rg_ids.data(), static_cast<uint32_t>(active_rg_ids.size()),
                    row_ids.data(), &got_count, tqex_gpu_store::kNoCol, nullptr, nullptr);
                if (sp_rc != 0) {
                    prog_ok = false;
                    break;
                }

                loaded_end = next_end;
                if (loaded_end >= upper_bound_end) {
                    const size_t topk_pruned = pr.surviving.size() - loaded_end;
                    if (topk_pruned > 0u) {
                        tqex::AddStorageRgPruned(static_cast<int64_t>(topk_pruned));
                    }
                    executed_sparse = true;
                    break;
                }

                // Strict tie-safe Top-K early termination & horizon tightening against ordered RGs.
                if (got_count >= window) {
                    bool kth_is_null = false;
                    int64_t kth_val = 0LL;
                    if (GpuFiltTopNFetchSingleFixedValue(
                            ctx.client, dt, ord_si[0], plan.ordered_sort_keys[0].type,
                            row_ids[static_cast<size_t>(window - 1u)], kth_is_null, kth_val)) {
                        // Because OrderRowGroupsForTopK orders RGs monotonically and adding rows can
                        // only improve kth_val, any RG where CanTerminateTopKBeforeRowGroup is true
                        // (and all subsequent RGs) can never contribute to the final Top-K.
                        size_t term_idx = loaded_end;
                        while (term_idx < upper_bound_end &&
                               !tqex::RowGroupPruner::CanTerminateTopKBeforeRowGroup(
                                   static_cast<uint64_t>(got_count), static_cast<uint64_t>(window),
                                   kth_is_null, kth_val, pr.surviving[term_idx], ord0_desc,
                                   ord0_nulls_first)) {
                            ++term_idx;
                        }
                        if (term_idx < upper_bound_end) {
                            upper_bound_end = term_idx;
                        }
                        if (loaded_end >= upper_bound_end) {
                            const size_t topk_pruned = pr.surviving.size() - loaded_end;
                            if (topk_pruned > 0u) {
                                tqex::AddStorageRgPruned(static_cast<int64_t>(topk_pruned));
                            }
                            executed_sparse = true;
                            break;
                        }
                    }
                }

                // Bail out to full-column compressed scan if ZoneMaps overlap across many RGs.
                if (loaded_end >= 128u && (upper_bound_end - loaded_end) > 128u) {
                    prog_ok = false;
                    break;
                }

                // Keep only RGs that contributed at least one row to the current Top-K window.
                carry_rgs.clear();
                std::unordered_set<uint32_t> kept_rg_idxs;
                for (uint32_t i = 0u; i < got_count; ++i) {
                    const uint64_t rid = static_cast<uint64_t>(row_ids[static_cast<size_t>(i)]);
                    for (size_t a = 0; a < active_rgs.size(); ++a) {
                        const tqex::RowGroupInfo &ri = active_rgs[a];
                        if (rid >= ri.row_start && rid < ri.row_start + ri.row_count) {
                            if (kept_rg_idxs.insert(ri.rg_idx).second) {
                                carry_rgs.push_back(ri);
                            }
                            break;
                        }
                    }
                }
                if (first_cached_batch) {
                    first_cached_batch = false;
                    batch_sz = 4u;
                } else {
                    batch_sz = std::min<size_t>(batch_sz * 4u, 64u);
                }
            }
            if (GpuFiltTopNTraceEnabled() && executed_sparse) {
                std::fprintf(stderr,
                             "TQEX_RES_FILTERED_TOPN_TRACE op=filtered_topn_sparse_topk got=%u "
                             "scanned_rgs=%llu total_surv=%llu\n",
                             static_cast<unsigned>(got_count),
                             static_cast<unsigned long long>(loaded_end),
                             static_cast<unsigned long long>(pr.surviving.size()));
            }
            (void)prog_ok;
        }
    }

    // Path B: String primary ORDER BY with selective ZoneMap RG pruning -> sparse-RG Top-N.
    if (!executed_sparse && spec.order_is_str[0] != 0 && !all_full_resident && pruned_ok &&
        GpuFiltTopNShouldUseSparse(pr.pruned_rgs, pr.surviving.size(), pr.total_rgs,
                                   pr.surviving_rows, pr.total_rows) &&
        store->res_sparse_filtered_topn != nullptr) {
        if (load_sparse_topn_slice(pr.surviving, direct_single_str)) {
            std::vector<uint32_t> rg_ids;
            GpuFiltTopNExtractRgIds(pr.surviving, rg_ids);
            emitted_strs.clear();
            got_count = 0u;
            const int sp_rc = store->res_sparse_filtered_topn(
                &spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()),
                row_ids.data(), &got_count,
                direct_single_str ? emit_col_idx : tqex_gpu_store::kNoCol,
                direct_single_str ? static_cast<tqex_gpu_store::ResTopNStrEmitFn>(str_cb) : nullptr,
                direct_single_str ? static_cast<void *>(&emitted_strs) : nullptr);
            if (sp_rc == 0) {
                executed_sparse = true;
                use_direct_emitted_strs = direct_single_str;
            }
        }
    }

    // Path C: Full-column compressed path (EnsureGpuFixedCompColumns + EnsureGpuVarcharNativeCompColumn).
    if (!executed_sparse) {
        std::vector<GpuFixedCompColSpec> fixed_specs;
        for (size_t p = 0; p < pset.fixed_preds.size(); ++p) {
            fixed_specs.push_back(
                GpuFixedCompColSpec(pred_si[p], scan.output_types[pset.fixed_preds[p].scan_slot]));
        }
        for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
            if (!spec.order_is_str[k]) {
                fixed_specs.push_back(GpuFixedCompColSpec(ord_si[k], plan.ordered_sort_keys[k].type));
            }
        }
        std::vector<StorageIndex> str_cols;
        if (pset.has_like) str_cols.push_back(like_si);
        if (pset.has_nonempty_str) str_cols.push_back(ne_si);
        for (size_t k = 0; k < plan.ordered_sort_keys.size(); ++k) {
            if (spec.order_is_str[k]) str_cols.push_back(ord_si[k]);
        }
        if (direct_single_str) str_cols.push_back(emit_str_si);

        if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_specs, str_cols,
                                       store)) {
            return false;
        }

        // If string primary ORDER BY uses COL_VARCHAR_NATIVE_COMP, NativeVarcharFilteredTopN
        // requires companion string columns in the same query to also be COL_VARCHAR_NATIVE_COMP.
        if (spec.order_is_str[0] != 0) {
            const tqex_gpu_store::ColKey ord0_key = {th, total_rows, spec.order_col_idx[0], 0u};
            if (store->has_col(ord0_key) == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
                std::unordered_set<uint32_t> upgraded;
                for (size_t i = 0; i < str_cols.size(); ++i) {
                    const uint32_t cidx = static_cast<uint32_t>(str_cols[i].GetPrimaryIndex());
                    if (!upgraded.insert(cidx).second) continue;
                    const tqex_gpu_store::ColKey sk = {th, total_rows, cidx, 0u};
                    if (store->has_col(sk) != tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
                        if (!EnsureGpuVarcharNativeCompColumn(ctx.client, dt, th, total_rows,
                                                              str_cols[i], store, false)) {
                            return false;
                        }
                    }
                }
            }
        }

        const bool skip_rowids = (direct_single_str && spec.num_order_keys == 1u &&
                                  spec.order_is_str[0] == 1 && emit_col_idx == spec.order_col_idx[0]);
        emitted_strs.clear();
        got_count = 0u;
        const int rc = store->res_filtered_topn(
            &spec,
            skip_rowids ? nullptr : row_ids.data(),
            &got_count,
            direct_single_str ? emit_col_idx : tqex_gpu_store::kNoCol,
            direct_single_str ? static_cast<tqex_gpu_store::ResTopNStrEmitFn>(str_cb) : nullptr,
            direct_single_str ? static_cast<void *>(&emitted_strs) : nullptr);
        if (GpuFiltTopNTraceEnabled()) {
            std::fprintf(stderr,
                         "TQEX_RES_FILTERED_TOPN_TRACE op=filtered_topn rc=%d got=%u ord0_str=%d "
                         "nkeys=%u like=%d ne=%d skip_rids=%d\n",
                         rc, static_cast<unsigned>(got_count), static_cast<int>(spec.order_is_str[0]),
                         static_cast<unsigned>(spec.num_order_keys),
                         static_cast<int>(spec.like_col_idx != tqex_gpu_store::kNoCol),
                         static_cast<int>(spec.nonempty_str_col_idx != tqex_gpu_store::kNoCol),
                         static_cast<int>(skip_rowids));
        }
        if (rc != 0) return false;
        use_direct_emitted_strs = direct_single_str;
    }

    const idx_t begin = std::min<idx_t>(static_cast<idx_t>(plan.ordered_offset),
                                        static_cast<idx_t>(got_count));
    const idx_t end = std::min<idx_t>(begin + static_cast<idx_t>(plan.ordered_limit),
                                      static_cast<idx_t>(got_count));
    const idx_t out_n = end - begin;
    if (out_n == 0) {
        out.SetCardinality(0);
        return true;
    }

    if (use_direct_emitted_strs) {
        if (emitted_strs.size() < end) return false;
        out.SetCardinality(out_n);
        for (idx_t i = begin; i < end; ++i) {
            const ResTopNStrRow &r = emitted_strs[static_cast<size_t>(i)];
            out.SetValue(0, i - begin, r.is_null ? Value(LogicalType::VARCHAR) : Value(r.text));
        }
        return true;
    }

    if (plan.ordered_late_materialized) {
        vector<int64_t> slice_rids;
        slice_rids.reserve(out_n);
        for (idx_t i = begin; i < end; ++i) {
            slice_rids.push_back(static_cast<int64_t>(row_ids[static_cast<size_t>(i)]));
        }
        FetchLateMaterializedRows(ctx, out, plan, slice_rids);
        return true;
    }

    // Non-late-materialized general fetch for <= 1024 winning row IDs
    vector<StorageIndex> storage_cols;
    storage_cols.reserve(plan.ordered_output_sources.size());
    for (idx_t c = 0; c < plan.ordered_output_sources.size(); ++c) {
        storage_cols.push_back(
            ResolveLateFetchStorageIndex(dt, scan.column_ids[plan.ordered_output_sources[c]]));
    }
    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx.client, dt)) {
        std::vector<uint64_t> slice_rids(static_cast<size_t>(out_n));
        for (idx_t i = 0; i < out_n; ++i) {
            slice_rids[static_cast<size_t>(i)] =
                static_cast<uint64_t>(row_ids[static_cast<size_t>(begin + i)]);
        }
        std::vector<uint32_t> col_ids(storage_cols.size());
        for (size_t c = 0; c < storage_cols.size(); ++c) {
            col_ids[c] = static_cast<uint32_t>(storage_cols[c].GetPrimaryIndex());
        }
        std::string err;
        if (!TqexFetchTzdbRowsFast(ctx.client, *tz, slice_rids, col_ids, plan.types, out, err) ||
            out.size() != out_n) {
            throw InternalException("resident GPU Top-N tzdb fetch failed: %s", err.c_str());
        }
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz->transport_kind()));
        return true;
    }
    DataChunk fetched;
    fetched.Initialize(ctx.client, plan.types);
    {
        Vector rowid_vec(LogicalType::ROW_TYPE, out_n);
        row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
        for (idx_t i = 0; i < out_n; ++i) {
            rdata[i] = static_cast<row_t>(row_ids[static_cast<size_t>(begin + i)]);
        }
        auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
        ColumnFetchState fetch_state;
        dt.GetStorage().Fetch(tx, fetched, storage_cols, rowid_vec, out_n, fetch_state);
        if (fetched.size() != out_n) {
            throw InternalException("resident GPU Top-N rowid was not visible in query transaction");
        }
    }
    for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
        VectorOperations::Copy(fetched.data[col], out.data[col], out_n, 0, 0);
    }
    out.SetCardinality(out_n);
    return true;
}

#else

bool TryGpuPointSelect(ExecutionContext &, const NativePlan &,
                       TqexExecutionSourceStateShared &, DataChunk &) {
    return false;
}

bool TryGpuFilteredTopN(ExecutionContext &, const NativePlan &,
                        TqexExecutionSourceStateShared &, DataChunk &) {
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
