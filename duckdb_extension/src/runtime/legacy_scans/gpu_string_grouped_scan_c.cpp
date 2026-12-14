// SPDX-License-Identifier: Apache-2.0
// Resident GPU Substring Contains Filtered String-Key Grouped Dispatcher (strict -std=c++11).
#include "runtime/legacy_scans/gpu_string_grouped_scan_internal.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

struct GpuStrGroupLateMatKey {
    bool is_null;
    std::string val;

    GpuStrGroupLateMatKey() : is_null(false), val() {}
    bool operator==(const GpuStrGroupLateMatKey &o) const {
        return is_null == o.is_null && (is_null || val == o.val);
    }
};

struct GpuStrGroupLateMatKeyHash {
    size_t operator()(const GpuStrGroupLateMatKey &k) const {
        if (k.is_null) {
            return static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        }
        return std::hash<std::string>()(k.val) ^ static_cast<size_t>(0xBF58476D1CE4E5B9ULL);
    }
};

struct GpuStrGroupLateMatAcc {
    uint64_t count;
    bool min0_valid;
    std::string min0;
    bool min1_valid;
    std::string min1;
    std::unordered_set<int64_t> dist_set;

    GpuStrGroupLateMatAcc()
        : count(0ULL), min0_valid(false), min0(), min1_valid(false), min1(), dist_set() {}
};

struct GpuStrGroupContainsRowLess {
    bool operator()(const GpuStrGroupContainsRow &a,
                    const GpuStrGroupContainsRow &b) const {
        if (a.count != b.count) return a.count > b.count;
        if (a.key_null != b.key_null) return !a.key_null;
        return GpuStrGroupBytesLess(a.key.data(), a.key.size(),
                                    b.key.data(), b.key.size());
    }
};

struct GpuStrGroupSliceKey {
    const char *ptr;
    uint32_t len;
    uint8_t is_null;
    bool operator==(const GpuStrGroupSliceKey &o) const {
        if (is_null != o.is_null) return false;
        if (is_null) return true;
        return len == o.len && (len == 0u || std::memcmp(ptr, o.ptr, len) == 0);
    }
};

struct GpuStrGroupSliceKeyHash {
    size_t operator()(const GpuStrGroupSliceKey &k) const {
        if (k.is_null) return static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        uint64_t h = 14695981039346656037ULL;
        const uint8_t *p = reinterpret_cast<const uint8_t *>(k.ptr);
        for (uint32_t i = 0u; i < k.len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GpuStrGroupSliceGroupEntry {
    GpuStrGroupSliceKey key;
    int32_t head;
    uint32_t count;
};

struct GpuStrGroupSliceGroupEntryLess {
    bool operator()(const GpuStrGroupSliceGroupEntry &a,
                    const GpuStrGroupSliceGroupEntry &b) const {
        if (a.count != b.count) return a.count > b.count;
        if (a.key.is_null != b.key.is_null) return !a.key.is_null;
        return GpuStrGroupBytesLess(a.key.ptr, a.key.len, b.key.ptr, b.key.len);
    }
};

} // namespace

bool TryGpuContainsGrouped(ExecutionContext &ctx, const NativePlan &p,
                                       TqexExecutionSourceStateShared &state, DataChunk &out,
                                       DuckTableEntry &dt, uint64_t total_rows,
                                       const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store->res_contains_grouped_agg) return false;
    if (p.string_filters.empty() || p.string_filters.size() > 3) return false;
    if (p.grouped_filtered_topn || p.grouped_unordered_limit || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 ||
        GroupedKeyCount(p) != 1 ||
        !p.grouped_affine_outputs.empty() || !p.grouped_literal_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_root_index >= 0 ||
        p.filter_program || p.fused_expression_program ||
        !p.string_transforms.empty() || p.string_case ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 ||
        p.grouped_offset < 0 || p.grouped_offset > 1024) {
        return false;
    }

    const auto &scan = *p.scan;
    const LogicalType &key_type = GroupedKeyType(p, 0);
    const idx_t key_col = p.grouped_keys.empty() ? p.grouped_group_key_input_index
                                                 : p.grouped_keys[0].runtime_source_index;
    if (key_type != LogicalType::VARCHAR || !StringType::GetCollation(key_type).empty() ||
        key_col >= scan.output_types.size() || key_col >= scan.column_ids.size() ||
        scan.column_ids[key_col].IsVirtualColumn() ||
        scan.output_types[key_col] != LogicalType::VARCHAR) {
        return false;
    }

    // Verify ALL pushed storage table filters are VARCHAR and owned by p.string_filters
    // (StorageOwnsAllStringPredicates skips non-VARCHAR table filters, so check explicitly!)
    if (ScanFiltersPushed(p)) {
        const auto &tfs = scan.table_filters->filters;
        for (auto it = tfs.begin(); it != tfs.end(); ++it) {
            if (it->first >= scan.output_types.size() ||
                scan.output_types[it->first] != LogicalType::VARCHAR) {
                return false;
            }
        }
        if (!StorageOwnsAllStringPredicates(p)) return false;
    }

    // Partition p.string_filters into optional (key <> ''), required like1, optional like2.
    // Prefer placing a positive LIKE in like1 so sparse-first filtering shrinks fastest.
    const NativeStringFilterSpec *sf_key = nullptr;
    const NativeStringFilterSpec *sf_like1 = nullptr;
    const NativeStringFilterSpec *sf_like2 = nullptr;
    for (idx_t i = 0; i < p.string_filters.size(); ++i) {
        const NativeStringFilterSpec &sf = p.string_filters[i];
        if (sf.input_index >= scan.output_types.size() || sf.input_index >= scan.column_ids.size() ||
            scan.column_ids[sf.input_index].IsVirtualColumn() ||
            scan.output_types[sf.input_index] != LogicalType::VARCHAR ||
            !StringType::GetCollation(scan.output_types[sf.input_index]).empty()) {
            return false;
        }
        if (sf.input_index == key_col && sf.kind == TQEX_STRING_PREDICATE_NE &&
            !sf.negate && sf.literal.empty()) {
            if (sf_key) return false;
            sf_key = &sf;
        } else if (sf.kind == TQEX_STRING_PREDICATE_LIKE &&
                   sf.like_kind == TQEX_STRING_LIKE_CONTAINS &&
                   !sf.literal.empty() &&
                   sf.literal.size() <= tqex_tcr_fused::kStrContainsMaxLiteral) {
            if (!sf_like1) {
                sf_like1 = &sf;
            } else if (!sf_like2) {
                if (sf_like1->negate && !sf.negate) {
                    sf_like2 = sf_like1;
                    sf_like1 = &sf;
                } else {
                    sf_like2 = &sf;
                }
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    if (!sf_like1) return false;

    // Validate aggregates: 1 COUNT(*) (ordered DESC), 0..2 MIN(VARCHAR), 0..1 COUNT(DISTINCT fixed)
    idx_t cnt_idx = DConstants::INVALID_INDEX;
    idx_t dist_idx = DConstants::INVALID_INDEX;
    idx_t dist_col = DConstants::INVALID_INDEX;
    LogicalType dist_type = LogicalType::SQLNULL;
    idx_t min_agg_idx[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    idx_t min_col[2] = {DConstants::INVALID_INDEX, DConstants::INVALID_INDEX};
    int32_t num_min = 0;

    for (idx_t i = 0; i < p.grouped_aggregates.size(); ++i) {
        const NativeGroupedAggregateSpec &a = p.grouped_aggregates[i];
        if (a.string_min) {
            if (num_min >= 2 || a.result_type != LogicalType::VARCHAR ||
                a.runtime_input_index >= scan.output_types.size() ||
                a.runtime_input_index >= scan.column_ids.size() ||
                scan.column_ids[a.runtime_input_index].IsVirtualColumn() ||
                scan.output_types[a.runtime_input_index] != LogicalType::VARCHAR ||
                !StringType::GetCollation(scan.output_types[a.runtime_input_index]).empty()) {
                return false;
            }
            min_agg_idx[num_min] = i;
            min_col[num_min] = a.runtime_input_index;
            ++num_min;
        } else if (a.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            if (cnt_idx != DConstants::INVALID_INDEX || a.result_type != LogicalType::BIGINT) {
                return false;
            }
            cnt_idx = i;
        } else if (a.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
            if (dist_idx != DConstants::INVALID_INDEX || a.result_type != LogicalType::BIGINT ||
                a.runtime_input_index >= scan.output_types.size() ||
                a.runtime_input_index >= scan.column_ids.size() ||
                scan.column_ids[a.runtime_input_index].IsVirtualColumn() ||
                !GpuStrGroupIsFixedIntType(a.input_type) ||
                scan.output_types[a.runtime_input_index] != a.input_type) {
                return false;
            }
            dist_idx = i;
            dist_col = a.runtime_input_index;
            dist_type = a.input_type;
        } else {
            return false;
        }
    }
    if (cnt_idx == DConstants::INVALID_INDEX || p.grouped_order_sources[0] != 1 + cnt_idx) {
        return false;
    }
    if (p.grouped_output_sources.size() != p.types.size()) return false;
    for (idx_t c = 0; c < p.grouped_output_sources.size(); ++c) {
        if (p.grouped_output_sources[c] > p.grouped_aggregates.size()) return false;
    }

    const uint64_t th = TqexGpuTableHash(dt);
    const StorageIndex key_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[key_col]);
    StorageIndex l1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf_like1->input_index]);
    StorageIndex l2_si, m0_si, m1_si, dist_si;
    if (sf_like2) l2_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sf_like2->input_index]);

    // General cost-based filter ordering: when two LIKE predicates have the same polarity,
    // evaluate already-resident or smaller on-disk compressed column first (via ColumnCompressedBytes)
    // so heavier filter columns are skipped on pruned RGs or late-materialized only on survivors.
    if (sf_like2 && sf_like1->negate == sf_like2->negate) {
        const uint32_t c1 = static_cast<uint32_t>(l1_si.GetPrimaryIndex());
        const uint32_t c2 = static_cast<uint32_t>(l2_si.GetPrimaryIndex());
        const bool r1 = GpuStrGroupIsFullStrResident(store, th, total_rows, c1);
        const bool r2 = GpuStrGroupIsFullStrResident(store, th, total_rows, c2);
        bool swap_likes = (!r1 && r2);
        if (!swap_likes && r1 == r2 && c1 != c2) {
            if (std::shared_ptr<TzdbTableHandle> tz_cost = FindTzdbForDuckTable(ctx.client, dt)) {
                const uint64_t b1 = tz_cost->ColumnCompressedBytes(c1);
                const uint64_t b2 = tz_cost->ColumnCompressedBytes(c2);
                if (b2 > 0ULL && b2 < b1) {
                    swap_likes = true;
                }
            }
        }
        if (swap_likes) {
            std::swap(sf_like1, sf_like2);
            std::swap(l1_si, l2_si);
        }
    }
    if (num_min >= 1) m0_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[min_col[0]]);
    if (num_min >= 2) m1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[min_col[1]]);
    if (dist_idx != DConstants::INVALID_INDEX) {
        dist_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[dist_col]);
    }

    const uint32_t key_cidx = static_cast<uint32_t>(key_si.GetPrimaryIndex());
    const uint32_t l1_cidx = static_cast<uint32_t>(l1_si.GetPrimaryIndex());
    const uint32_t l2_cidx =
        sf_like2 ? static_cast<uint32_t>(l2_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t m0_cidx =
        (num_min >= 1) ? static_cast<uint32_t>(m0_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t m1_cidx =
        (num_min >= 2) ? static_cast<uint32_t>(m1_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t dist_cidx = (dist_idx != DConstants::INVALID_INDEX)
                                   ? static_cast<uint32_t>(dist_si.GetPrimaryIndex())
                                   : tqex_gpu_store::kNoCol;

    tqex_gpu_store::ResContainsGroupSpec spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.table_hash = th;
    spec.row_count = total_rows;
    spec.key_str_col_idx = key_cidx;
    spec.filter_key_nonempty = sf_key ? 1 : 0;
    spec.like1_col_idx = l1_cidx;
    spec.like1_lit = sf_like1->literal.data();
    spec.like1_len = static_cast<uint32_t>(sf_like1->literal.size());
    spec.like1_negate = sf_like1->negate ? 1 : 0;
    spec.like2_col_idx = l2_cidx;
    spec.like2_lit = sf_like2 ? sf_like2->literal.data() : nullptr;
    spec.like2_len = sf_like2 ? static_cast<uint32_t>(sf_like2->literal.size()) : 0u;
    spec.like2_negate = (sf_like2 && sf_like2->negate) ? 1 : 0;
    spec.min0_str_col_idx = m0_cidx;
    spec.min1_str_col_idx = m1_cidx;
    spec.distinct_col_idx = dist_cidx;
    spec.window = static_cast<uint32_t>(p.grouped_limit + p.grouped_offset);

    const bool trace_en = (std::getenv("TQEX_RES_STRING_GROUPED_TRACE") != nullptr);
    const auto ts_now = []() { return std::chrono::steady_clock::now(); };
    const auto ts_ms = [](const std::chrono::steady_clock::time_point &a,
                          const std::chrono::steady_clock::time_point &b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_start = trace_en ? ts_now() : std::chrono::steady_clock::time_point();

    const bool primary_already_resident =
        GpuStrGroupIsFullStrResident(store, th, total_rows, key_cidx) &&
        GpuStrGroupIsFullStrResident(store, th, total_rows, l1_cidx);
    bool all_full_resident =
        primary_already_resident &&
        (!sf_like2 || GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) &&
        (num_min < 1 || GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) &&
        (num_min < 2 || GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) &&
        (dist_idx == DConstants::INVALID_INDEX ||
         GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

    // Stage 1: Zero-pin RowGroup ZoneMap / StringStats pruning before Cold uploads.
    // When primary predicate columns are already resident in VRAM, skip the 800-RG StringStats
    // scan and only bind RowGroupCollectionView (O(1)) for direct late-materialization bucketing.
    tqex::RowGroupCollectionView rg_view;
    tqex::RowGroupPruneResult pr;
    bool rg_view_ok = false;
    bool pruned_ok = false;
    {
        std::vector<StorageIndex> empty_cols;
        rg_view_ok = rg_view.Init(ctx.client, dt, empty_cols);
        if (rg_view_ok && !primary_already_resident) {
            vector<StorageIndex> scan_storage_cols;
            scan_storage_cols.reserve(scan.column_ids.size());
            for (idx_t ci = 0; ci < scan.column_ids.size(); ++ci) {
                if (scan.column_ids[ci].IsVirtualColumn()) {
                    scan_storage_cols.push_back(StorageIndex());
                } else {
                    scan_storage_cols.push_back(ResolveLateFetchStorageIndex(dt, scan.column_ids[ci]));
                }
            }
            pruned_ok = tqex::RowGroupPruner::PruneRowGroupsFromTableFiltersView(
                rg_view, scan.table_filters.get(), scan_storage_cols,
                scan.output_types, pr);
        }
    }
    if (pruned_ok) {
        uint32_t total_pruned = pr.pruned_rgs;
        if (sf_key && !pr.surviving.empty()) {
            uint32_t ep = 0u;
            GpuStrGroupPruneByStringStats(rg_view, key_si.GetPrimaryIndex(),
                                          true, 0u, false, pr.surviving, pr.surviving_rows, ep);
            total_pruned += ep;
        }
        if (!pr.surviving.empty()) {
            uint32_t ep = 0u;
            const uint32_t l1_min =
                (sf_like1->negate == 0) ? static_cast<uint32_t>(sf_like1->literal.size()) : 0u;
            GpuStrGroupPruneByStringStats(rg_view, l1_si.GetPrimaryIndex(),
                                          false, l1_min, sf_like1->negate != 0, pr.surviving,
                                          pr.surviving_rows, ep);
            total_pruned += ep;
        }
        if (sf_like2 && !pr.surviving.empty()) {
            uint32_t ep = 0u;
            const uint32_t l2_min =
                (sf_like2->negate == 0) ? static_cast<uint32_t>(sf_like2->literal.size()) : 0u;
            GpuStrGroupPruneByStringStats(rg_view, l2_si.GetPrimaryIndex(),
                                          false, l2_min, sf_like2->negate != 0, pr.surviving,
                                          pr.surviving_rows, ep);
            total_pruned += ep;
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

    p.aggregate_backend.Wait();

    std::vector<GpuStrGroupContainsRow> emitted;
    bool executed = false;

    auto run_sparse_contains = [&](const std::vector<tqex::RowGroupInfo> &target_rgs) -> bool {
        if (!rg_view_ok || target_rgs.empty() || !store->res_sparse_contains_grouped) {
            return false;
        }
        struct SparseColLoad {
            bool is_fixed;
            StorageIndex si;
            LogicalType lt;
        };
        std::vector<SparseColLoad> tasks;
        std::unordered_set<uint32_t> seen_str;
        auto enqueue_ss = [&](StorageIndex si, uint32_t cidx) {
            if (!seen_str.insert(cidx).second) return;
            if (GpuStrGroupIsFullStrResident(store, th, total_rows, cidx)) return;
            SparseColLoad t;
            t.is_fixed = false;
            t.si = si;
            t.lt = LogicalType::VARCHAR;
            tasks.push_back(t);
        };
        enqueue_ss(key_si, key_cidx);
        enqueue_ss(l1_si, l1_cidx);
        if (sf_like2) enqueue_ss(l2_si, l2_cidx);
        if (num_min >= 1) enqueue_ss(m0_si, m0_cidx);
        if (num_min >= 2) enqueue_ss(m1_si, m1_cidx);
        if (dist_idx != DConstants::INVALID_INDEX &&
            !GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx)) {
            SparseColLoad t;
            t.is_fixed = true;
            t.si = dist_si;
            t.lt = dist_type;
            tasks.push_back(t);
        }
        if (tasks.empty()) {
            SparseColLoad anchor;
            anchor.is_fixed = false;
            anchor.si = key_si;
            anchor.lt = LogicalType::VARCHAR;
            tasks.push_back(anchor);
        }

        auto run_one = [&](const SparseColLoad &t) -> bool {
            if (t.is_fixed) {
                return EnsureGpuSparseRgFixed(ctx.client, rg_view, th, total_rows, t.si, t.lt,
                                              target_rgs, store);
            }
            return EnsureGpuSparseRgVarchar(ctx.client, rg_view, th, total_rows, t.si, target_rgs,
                                            store);
        };
        if (tasks.size() >= 2u && target_rgs.size() >= 4u) {
            std::atomic<bool> failed(false);
            tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
            std::vector<std::thread> threads;
            threads.reserve(tasks.size() - 1u);
            for (size_t i = 1u; i < tasks.size(); ++i) {
                threads.emplace_back([&, i]() {
                    tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
                    if (!run_one(tasks[i])) {
                        failed.store(true, std::memory_order_release);
                    }
                });
            }
            if (!run_one(tasks[0])) {
                failed.store(true, std::memory_order_release);
            }
            for (size_t i = 0u; i < threads.size(); ++i) {
                threads[i].join();
            }
            if (failed.load(std::memory_order_acquire)) {
                return false;
            }
        } else {
            for (size_t i = 0u; i < tasks.size(); ++i) {
                if (!run_one(tasks[i])) {
                    return false;
                }
            }
        }

        std::vector<uint32_t> rg_ids;
        rg_ids.reserve(target_rgs.size());
        for (size_t i = 0; i < target_rgs.size(); ++i) {
            rg_ids.push_back(target_rgs[i].rg_idx);
        }
        emitted.clear();
        return store->res_sparse_contains_grouped(
                   &spec, rg_ids.data(), static_cast<uint32_t>(rg_ids.size()),
                   GpuStrGroupContainsEmitCb, &emitted) == 0;
    };

    const bool has_unloaded_extra_s2 =
        (sf_like2 && l2_cidx != key_cidx && l2_cidx != l1_cidx &&
         !GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) ||
        (num_min >= 1 && m0_cidx != key_cidx && m0_cidx != l1_cidx &&
         !GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) ||
        (num_min >= 2 && m1_cidx != key_cidx && m1_cidx != l1_cidx &&
         !GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) ||
        (dist_idx != DConstants::INVALID_INDEX &&
         !GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

    // Stage 2: Run sparse-RG directly only when surviving RGs are genuinely sparse so we never
    // eagerly load heavy extra columns via O(num_rgs) sparse uploads when Stage 3 late-mat or
    // full-column double-buffered compressed streaming is cheaper.
    const bool stage2_sparse_worthwhile =
        (pr.surviving.size() <= 16u) ||
        (!has_unloaded_extra_s2 && pr.surviving_rows * 2ULL <= pr.total_rows &&
         pr.surviving.size() <= 96u) ||
        (has_unloaded_extra_s2 && pr.surviving_rows * 4ULL <= pr.total_rows &&
         pr.surviving.size() <= 64u);
    if (!all_full_resident && pruned_ok && pr.pruned_rgs > 0u && stage2_sparse_worthwhile) {
        executed = run_sparse_contains(pr.surviving);
    }

    bool late_mat_used = false;
    bool emitted_already_sliced = false;
    uint32_t late_mat_probe_got = 0u;
    double ms_stage1 = 0.0, ms_ensure = 0.0, ms_gpu_probe = 0.0, ms_l2 = 0.0, ms_group = 0.0,
           ms_m0 = 0.0, ms_m1 = 0.0, ms_dist = 0.0;
    uint32_t n_win_trace = 0u;
    if (trace_en) ms_stage1 = ts_ms(t_start, ts_now());

    // Stage 3: Strict cost-ordered predicate-first chaining + 3-phase selective late materialization:
    //   1) Load key_si (for key <> '') and l1_si (positive LIKE) concurrently as
    //      COL_VARCHAR_NATIVE_COMP via EnsureGpuVarcharNativeCompColumns.
    //   2) When extra payload/secondary-predicate columns (l2, min0, min1, distinct) are NOT yet
    //      resident in VRAM, run the unordered GPU row-ID collector (res_filtered_topn with
    //      num_order_keys = 0) over (key <> '' AND like1) while emitting key strings straight from
    //      VRAM. If <= 65536 rows match:
    //        - Phase 2: fetch ONLY l2_si (if present & distinct from key) in parallel via
    //          segment-batched Dict/FSST/Uncompressed readers and apply sf_like2;
    //        - Phase 3: group by key, pick ONLY the Top-(offset+limit) winning groups, and fetch
    //          unloaded MIN / COUNT(DISTINCT) columns strictly for those winning groups' rows!
    //   3) Otherwise (all columns resident or > 65536 rows matched), execute full-VRAM
    //      res_contains_grouped_agg.
    if (!executed) {
        std::vector<StorageIndex> primary_str_cols;
        primary_str_cols.push_back(key_si);
        if (l1_cidx != key_cidx) {
            primary_str_cols.push_back(l1_si);
        }
        const auto t_ens0 = trace_en ? ts_now() : std::chrono::steady_clock::time_point();
        if (!EnsureGpuVarcharNativeCompColumns(ctx.client, dt, th, total_rows, primary_str_cols,
                                               store)) {
            return false;
        }
        if (trace_en) ms_ensure = ts_ms(t_ens0, ts_now());

        const bool has_unloaded_extra =
            (sf_like2 && l2_cidx != key_cidx && l2_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, l2_cidx)) ||
            (num_min >= 1 && m0_cidx != key_cidx && m0_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, m0_cidx)) ||
            (num_min >= 2 && m1_cidx != key_cidx && m1_cidx != l1_cidx &&
             !GpuStrGroupIsFullStrResident(store, th, total_rows, m1_cidx)) ||
            (dist_idx != DConstants::INVALID_INDEX &&
             !GpuStrGroupIsFullFixedResident(store, th, total_rows, dist_cidx));

        static const uint32_t kProbeWindow = 131072u;
        const bool skip_probe_negated_only =
            (sf_like1->negate != 0 && !sf_key && total_rows > static_cast<uint64_t>(kProbeWindow));

        if (has_unloaded_extra && !skip_probe_negated_only && store->res_filtered_topn != nullptr) {
            const tqex_gpu_store::ColKey k_key = {th, total_rows, key_cidx, 0u};
            const tqex_gpu_store::ColKey l1_key = {th, total_rows, l1_cidx, 0u};
            const int32_t k_layout = store->has_col(k_key);
            const int32_t l1_layout = store->has_col(l1_key);
            const bool primary_supported =
                (k_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                 k_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
                 k_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
                 k_layout == tqex_gpu_store::COL_VARCHAR_COMP) &&
                (l1_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                 l1_layout == tqex_gpu_store::COL_VARCHAR_DICT ||
                 l1_layout == tqex_gpu_store::COL_VARCHAR_FLAT ||
                 l1_layout == tqex_gpu_store::COL_VARCHAR_COMP);
            if (primary_supported) {
                tqex_gpu_store::ResFilteredTopNSpec pspec;
                std::memset(&pspec, 0, sizeof(pspec));
                pspec.table_hash = th;
                pspec.row_count = total_rows;
                pspec.like_col_idx = l1_cidx;
                pspec.like_lit = sf_like1->literal.data();
                pspec.like_len = static_cast<uint32_t>(sf_like1->literal.size());
                pspec.like_negate = sf_like1->negate ? 1 : 0;
                pspec.nonempty_str_col_idx = sf_key ? key_cidx : tqex_gpu_store::kNoCol;
                pspec.num_preds = 0u;
                pspec.num_order_keys = 0u;
                pspec.window = kProbeWindow;

                const bool can_emit_key_gpu =
                    (k_layout == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                     k_layout == tqex_gpu_store::COL_VARCHAR_DICT);
                // Overlap scoped worker pool thread startup with the GPU filter kernel!
                const size_t hw = static_cast<size_t>(
                    std::max<idx_t>(1, TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()));
                const size_t pool_nw =
                    (total_rows >= TqexGetTableRowGroupSize(ctx.client, dt) * 8ULL &&
                     hw > 1u)
                        ? std::min<size_t>(hw, 16u)
                        : 1u;
                GpuStrGroupScopedPool pool(pool_nw);

                std::unique_ptr<uint32_t[]> probe_rids(new uint32_t[kProbeWindow]);
                GpuStrGroupFlatStrPool key_pool;
                if (can_emit_key_gpu) {
                    key_pool.Reserve(8192u, 262144u);
                }
                uint32_t probe_got = 0u;
                const auto t_p0 = trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                const int prc = store->res_filtered_topn(
                    &pspec, probe_rids.get(), &probe_got,
                    can_emit_key_gpu ? key_cidx : tqex_gpu_store::kNoCol,
                    can_emit_key_gpu ? GpuStrGroupLateEmitKeyCb : nullptr,
                    can_emit_key_gpu ? static_cast<void *>(&key_pool) : nullptr);
                if (trace_en) ms_gpu_probe = ts_ms(t_p0, ts_now());
                if (prc == 0 && probe_got == 0u) {
                    if (pruned_ok) {
                        tqex::AddStorageRgPruned(static_cast<int64_t>(pr.surviving.size()));
                    } else if (rg_view_ok && rg_view.IsTzdb()) {
                        if (rg_view.Tzdb()->rg_count() > 0u) {
                            tqex::AddStorageRgPruned(
                                static_cast<int64_t>(rg_view.Tzdb()->rg_count()));
                        }
                    } else if (rg_view_ok && rg_view.Collection()) {
                        int64_t nrg = 0;
                        RowGroupCollection &coll = *rg_view.Collection();
                        while (coll.GetRowGroup(nrg) != nullptr) ++nrg;
                        if (nrg > 0) tqex::AddStorageRgPruned(nrg);
                    }
                    out.SetCardinality(0);
                    return true;
                }
                if (prc == 0 && probe_got <= kProbeWindow) {
                    const char *l2_pat =
                        sf_like2 ? reinterpret_cast<const char *>(sf_like2->literal.data())
                                 : nullptr;
                    const size_t l2_plen = sf_like2 ? sf_like2->literal.size() : 0u;
                    const bool l2_neg = (sf_like2 && sf_like2->negate != 0);

                    auto &tx = DuckTransaction::Get(ctx.client, dt.catalog);
                    bool late_ok = false;

                    if (rg_view_ok && rg_view.Collection()) {
                        RowGroupCollection &coll = *rg_view.Collection();
                        std::vector<GpuStrGroupRgSpan> rg_spans;
                        if (pruned_ok && !pr.surviving.empty()) {
                            rg_spans.reserve(pr.surviving.size());
                            for (size_t i = 0; i < pr.surviving.size(); ++i) {
                                GpuStrGroupRgSpan sp;
                                sp.rg_idx = pr.surviving[i].rg_idx;
                                sp.row_start = pr.surviving[i].row_start;
                                sp.row_count = pr.surviving[i].row_count;
                                rg_spans.push_back(sp);
                            }
                        } else {
                            for (int64_t gi = 0;; ++gi) {
                                RowGroup *rg = coll.GetRowGroup(gi);
                                if (!rg) break;
                                GpuStrGroupRgSpan sp;
                                sp.rg_idx = static_cast<uint32_t>(gi);
                                sp.row_start = static_cast<uint64_t>(rg->start);
                                sp.row_count = static_cast<uint32_t>(rg->count);
                                rg_spans.push_back(sp);
                            }
                        }

                        std::vector<GpuStrGroupLateRgWork> rg_work;
                        if (!rg_spans.empty() &&
                            GpuStrGroupBuildRgBucketsFromSpans(rg_spans, probe_rids.get(),
                                                               probe_got, rg_work)) {
                            const size_t newly_pruned =
                                (rg_spans.size() > rg_work.size())
                                    ? (rg_spans.size() - rg_work.size())
                                    : 0u;
                            if (newly_pruned > 0u) {
                                tqex::AddStorageRgPruned(static_cast<int64_t>(newly_pruned));
                            }

                            late_ok = true;
                            std::vector<std::vector<char>> key_fallback_bufs;
                            std::vector<GpuStrGroupArenaSpan> key_fallback_spans;
                            const bool use_key_pool =
                                (key_pool.Size() == static_cast<size_t>(probe_got));
                            if (!use_key_pool) {
                                late_ok = GpuStrGroupParallelFetchVarcharArena(
                                    ctx.client, dt, coll, tx, pool, rg_work, key_si,
                                    probe_rids.get(), probe_got, false, nullptr, 0u, false, true,
                                    key_fallback_bufs, key_fallback_spans);
                            }

                            auto get_key_slice = [&](uint32_t pidx) -> GpuStrGroupSliceKey {
                                GpuStrGroupSliceKey sk;
                                if (use_key_pool) {
                                    sk.is_null = key_pool.nulls[pidx];
                                    sk.len = key_pool.lens[pidx];
                                    sk.ptr = (!sk.is_null && sk.len > 0u)
                                                 ? (key_pool.bytes.data() + key_pool.offs[pidx])
                                                 : nullptr;
                                } else {
                                    const GpuStrGroupArenaSpan &as = key_fallback_spans[pidx];
                                    sk.is_null = as.is_null;
                                    sk.len = as.len;
                                    sk.ptr = (!sk.is_null && sk.len > 0u)
                                                 ? (key_fallback_bufs[as.worker_id].data() + as.off)
                                                 : nullptr;
                                }
                                return sk;
                            };

                            // Phase 2: evaluate sf_like2 inside worker threads (zero per-row mallocs!)
                            const auto t_l20 =
                                trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                            std::vector<std::vector<char>> l2_worker_bufs;
                            std::vector<GpuStrGroupArenaSpan> l2_spans;
                            const bool l2_aliased_to_min =
                                sf_like2 && ((num_min >= 1 && m0_cidx == l2_cidx) ||
                                             (num_min >= 2 && m1_cidx == l2_cidx));
                            std::vector<uint32_t> surv_indices;
                            if (late_ok) {
                                if (sf_like2) {
                                    if (l2_cidx == key_cidx) {
                                        surv_indices.reserve(static_cast<size_t>(probe_got));
                                        for (uint32_t i = 0u; i < probe_got; ++i) {
                                            const GpuStrGroupSliceKey kv = get_key_slice(i);
                                            if (kv.is_null) continue;
                                            const bool hit = GpuStrGroupContainsBytes(
                                                kv.ptr, kv.len, l2_pat, l2_plen);
                                            if (l2_neg ? hit : !hit) continue;
                                            surv_indices.push_back(i);
                                        }
                                    } else {
                                        late_ok = GpuStrGroupParallelFetchVarcharArena(
                                            ctx.client, dt, coll, tx, pool, rg_work, l2_si,
                                            probe_rids.get(), probe_got, true, l2_pat, l2_plen,
                                            l2_neg, l2_aliased_to_min, l2_worker_bufs, l2_spans);
                                        if (late_ok) {
                                            surv_indices.reserve(static_cast<size_t>(probe_got));
                                            for (uint32_t i = 0u; i < probe_got; ++i) {
                                                if (l2_spans[i].passed != 0u) {
                                                    surv_indices.push_back(i);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    surv_indices.resize(static_cast<size_t>(probe_got));
                                    for (uint32_t i = 0u; i < probe_got; ++i) surv_indices[i] = i;
                                }
                            }

                            // Phase 3: Zero-copy slice grouping + intrusive row chains + single fused
                            // parallel payload pass for winning Top-[offset..offset+limit) groups!
                            if (trace_en) ms_l2 = ts_ms(t_l20, ts_now());
                            const auto t_g0 =
                                trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                            if (late_ok) {
                                // Flat open-addressing hash table (1 allocation, zero per-key heap nodes!)
                                size_t ht_cap = 256u;
                                const size_t ht_min = surv_indices.size() * 2u + 32u;
                                while (ht_cap < ht_min) ht_cap <<= 1u;
                                const size_t ht_mask = ht_cap - 1u;
                                std::vector<uint32_t> ht_slot(ht_cap, UINT32_MAX);
                                std::vector<uint64_t> ht_hash(ht_cap, 0ULL);
                                std::vector<GpuStrGroupSliceGroupEntry> grp_list;
                                std::vector<int32_t> row_next(static_cast<size_t>(probe_got), -1);
                                grp_list.reserve(std::min<size_t>(surv_indices.size(), 4096u));
                                GpuStrGroupSliceKeyHash hasher;

                                for (size_t si = 0; si < surv_indices.size(); ++si) {
                                    const uint32_t pidx = surv_indices[si];
                                    const GpuStrGroupSliceKey gk = get_key_slice(pidx);
                                    const uint64_t kh = static_cast<uint64_t>(hasher(gk));
                                    size_t slot = static_cast<size_t>(kh) & ht_mask;
                                    for (;;) {
                                        const uint32_t gi = ht_slot[slot];
                                        if (gi == UINT32_MAX) {
                                            const uint32_t ngi =
                                                static_cast<uint32_t>(grp_list.size());
                                            ht_slot[slot] = ngi;
                                            ht_hash[slot] = kh;
                                            GpuStrGroupSliceGroupEntry ent;
                                            ent.key = gk;
                                            ent.head = static_cast<int32_t>(pidx);
                                            ent.count = 1u;
                                            grp_list.push_back(ent);
                                            break;
                                        }
                                        if (ht_hash[slot] == kh && grp_list[gi].key == gk) {
                                            GpuStrGroupSliceGroupEntry &ent = grp_list[gi];
                                            row_next[pidx] = ent.head;
                                            ent.head = static_cast<int32_t>(pidx);
                                            ++ent.count;
                                            break;
                                        }
                                        slot = (slot + 1u) & ht_mask;
                                    }
                                }

                                const size_t w_begin = std::min<size_t>(
                                    static_cast<size_t>(p.grouped_offset), grp_list.size());
                                const size_t w_end = std::min<size_t>(
                                    w_begin + static_cast<size_t>(p.grouped_limit),
                                    grp_list.size());
                                const size_t w_cnt = w_end - w_begin;

                                if (w_end < grp_list.size()) {
                                    std::partial_sort(grp_list.begin(),
                                                      grp_list.begin() + static_cast<ptrdiff_t>(w_end),
                                                      grp_list.end(),
                                                      GpuStrGroupSliceGroupEntryLess());
                                } else {
                                    std::sort(grp_list.begin(), grp_list.end(),
                                              GpuStrGroupSliceGroupEntryLess());
                                }

                                emitted.clear();
                                emitted.resize(w_cnt);
                                for (size_t w = 0u; w < w_cnt; ++w) {
                                    const GpuStrGroupSliceGroupEntry &ge = grp_list[w_begin + w];
                                    emitted[w].key_null = (ge.key.is_null != 0u);
                                    if (!emitted[w].key_null && ge.key.len > 0u && ge.key.ptr) {
                                        emitted[w].key.assign(ge.key.ptr, ge.key.len);
                                    }
                                    emitted[w].min0_null = true;
                                    emitted[w].min1_null = true;
                                    emitted[w].count = static_cast<uint64_t>(ge.count);
                                    emitted[w].distinct_cnt = 0ULL;
                                }

                                auto fold_min_from_key = [&](bool is_m1) {
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        bool &is_null = is_m1 ? emitted[w].min1_null
                                                              : emitted[w].min0_null;
                                        string &dst = is_m1 ? emitted[w].min1 : emitted[w].min0;
                                        const GpuStrGroupSliceKey &kv = grp_list[w_begin + w].key;
                                        if (!kv.is_null) {
                                            is_null = false;
                                            if (kv.len > 0u && kv.ptr) {
                                                dst.assign(kv.ptr, kv.len);
                                            } else {
                                                dst.clear();
                                            }
                                        }
                                    }
                                };
                                auto fold_min_from_l2 = [&](bool is_m1) {
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        bool &is_null = is_m1 ? emitted[w].min1_null
                                                              : emitted[w].min0_null;
                                        string &dst = is_m1 ? emitted[w].min1 : emitted[w].min0;
                                        const char *best_p = nullptr;
                                        uint32_t best_l = 0u;
                                        bool has_best = false;
                                        for (int32_t cur = grp_list[w_begin + w].head; cur >= 0;
                                             cur = row_next[static_cast<size_t>(cur)]) {
                                            const GpuStrGroupArenaSpan &sp =
                                                l2_spans[static_cast<size_t>(cur)];
                                            if (sp.is_null != 0u) continue;
                                            const char *pstr =
                                                (sp.len > 0u)
                                                    ? (l2_worker_bufs[sp.worker_id].data() + sp.off)
                                                    : nullptr;
                                            if (!has_best ||
                                                GpuStrGroupBytesLess(pstr, sp.len, best_p, best_l)) {
                                                has_best = true;
                                                best_p = pstr;
                                                best_l = sp.len;
                                            }
                                        }
                                        if (has_best) {
                                            is_null = false;
                                            if (best_l > 0u && best_p) {
                                                dst.assign(best_p, best_l);
                                            } else {
                                                dst.clear();
                                            }
                                        }
                                    }
                                };

                                bool need_m0_fetch = false;
                                if (num_min >= 1 && w_cnt > 0u) {
                                    if (m0_cidx == key_cidx) {
                                        fold_min_from_key(false);
                                    } else if (sf_like2 && m0_cidx == l2_cidx) {
                                        fold_min_from_l2(false);
                                    } else {
                                        need_m0_fetch = true;
                                    }
                                }
                                bool need_m1_fetch = false;
                                if (num_min >= 2 && w_cnt > 0u) {
                                    if (m1_cidx == key_cidx) {
                                        fold_min_from_key(true);
                                    } else if (sf_like2 && m1_cidx == l2_cidx) {
                                        fold_min_from_l2(true);
                                    } else {
                                        need_m1_fetch = true;
                                    }
                                }
                                const bool need_dist_fetch =
                                    (dist_idx != DConstants::INVALID_INDEX && w_cnt > 0u);
                                if (trace_en) ms_group = ts_ms(t_g0, ts_now());

                                if (need_m0_fetch || need_m1_fetch || need_dist_fetch) {
                                    std::vector<GpuStrGroupWinRowRef> win_refs;
                                    size_t total_win_rows = 0u;
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        total_win_rows +=
                                            static_cast<size_t>(grp_list[w_begin + w].count);
                                    }
                                    win_refs.reserve(total_win_rows);
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        for (int32_t cur = grp_list[w_begin + w].head; cur >= 0;
                                             cur = row_next[static_cast<size_t>(cur)]) {
                                            GpuStrGroupWinRowRef wr;
                                            wr.row_id = probe_rids[static_cast<size_t>(cur)];
                                            wr.win_grp = static_cast<uint32_t>(w);
                                            win_refs.push_back(wr);
                                        }
                                    }
                                    std::sort(win_refs.begin(), win_refs.end());
                                    const uint32_t n_win = static_cast<uint32_t>(win_refs.size());
                                    n_win_trace = n_win;
                                    std::vector<uint32_t> win_rids(n_win);
                                    for (uint32_t i = 0u; i < n_win; ++i) {
                                        win_rids[i] = win_refs[i].row_id;
                                    }
                                    std::vector<GpuStrGroupLateRgWork> win_rg_work;
                                    late_ok = GpuStrGroupBuildRgBucketsFromSpans(
                                        rg_spans, win_rids.data(), n_win, win_rg_work);

                                    const bool m1_alias_m0 =
                                        (need_m0_fetch && need_m1_fetch && m1_cidx == m0_cidx);
                                    std::vector<int64_t> d_vals;
                                    std::vector<uint8_t> d_valids;
                                    const auto t_p30 =
                                        trace_en ? ts_now() : std::chrono::steady_clock::time_point();
                                    if (late_ok) {
                                        late_ok = GpuStrGroupParallelFetchWinningPayloads(
                                            ctx.client, dt, coll, tx, pool, win_rg_work,
                                            win_rids.data(), win_refs.data(), n_win, w_cnt,
                                            need_m0_fetch, m0_si, need_m1_fetch && !m1_alias_m0,
                                            m1_si, need_dist_fetch, dist_si, dist_type, emitted,
                                            d_vals, d_valids);
                                    }
                                    if (late_ok && m1_alias_m0) {
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            emitted[w].min1_null = emitted[w].min0_null;
                                            emitted[w].min1 = emitted[w].min0;
                                        }
                                    }
                                    if (late_ok && need_dist_fetch) {
                                        std::vector<std::vector<int64_t>> gvals(w_cnt);
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            gvals[w].reserve(
                                                static_cast<size_t>(emitted[w].count));
                                        }
                                        for (uint32_t i = 0u; i < n_win; ++i) {
                                            if (d_valids[i] != 0u) {
                                                gvals[win_refs[i].win_grp].push_back(d_vals[i]);
                                            }
                                        }
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            std::vector<int64_t> &gv = gvals[w];
                                            std::sort(gv.begin(), gv.end());
                                            emitted[w].distinct_cnt = static_cast<uint64_t>(
                                                std::unique(gv.begin(), gv.end()) - gv.begin());
                                        }
                                    }
                                    if (trace_en) ms_dist = ts_ms(t_p30, ts_now());
                                }

                                if (late_ok) {
                                    executed = true;
                                    emitted_already_sliced = true;
                                    late_mat_used = true;
                                    late_mat_probe_got = probe_got;
                                }
                            }
                        }
                    }

                    if (!late_ok) {
                        std::shared_ptr<TzdbTableHandle> tz_late =
                            rg_view.IsTzdb() ? rg_view.Tzdb() : FindTzdbForDuckTable(ctx.client, dt);

                        if (tz_late) {
                            // Compute exact sorted list of surviving RGs touched by probe_rids.
                            const auto &rstarts = tz_late->rg_row_starts();
                            const auto &rcounts = tz_late->rg_row_counts();
                            const uint32_t tz_num_rgs = tz_late->rg_count();
                            std::vector<uint8_t> rg_hit(tz_num_rgs, 0u);
                            bool rg_map_ok = !rstarts.empty();
                            for (uint32_t i = 0u; i < probe_got && rg_map_ok; ++i) {
                                const uint64_t rid = static_cast<uint64_t>(probe_rids[i]);
                                auto it = std::upper_bound(rstarts.begin(), rstarts.end(), rid);
                                if (it == rstarts.begin()) {
                                    rg_map_ok = false;
                                    break;
                                }
                                const uint32_t rg =
                                    static_cast<uint32_t>((it - rstarts.begin()) - 1);
                                if (rg >= tz_num_rgs) {
                                    rg_map_ok = false;
                                    break;
                                }
                                rg_hit[rg] = 1u;
                            }
                            std::vector<tqex::RowGroupInfo> probe_surv_rgs;
                            uint64_t l2_uncomp_bytes = 0ULL;
                            if (rg_map_ok) {
                                probe_surv_rgs.reserve(tz_num_rgs);
                                for (uint32_t rg = 0u; rg < tz_num_rgs; ++rg) {
                                    if (!rg_hit[rg]) continue;
                                    tqex::RowGroupInfo info;
                                    info.rg_idx = rg;
                                    info.row_start = rstarts[rg];
                                    info.row_count = rcounts[rg];
                                    probe_surv_rgs.push_back(info);
                                    if (sf_like2 && l2_cidx != key_cidx &&
                                        l2_cidx < tz_late->num_cols()) {
                                        l2_uncomp_bytes += static_cast<uint64_t>(
                                            tz_late->chunk(l2_cidx, rg).uncompressed_bytes);
                                    }
                                }
                                if (tz_num_rgs > probe_surv_rgs.size()) {
                                    tqex::AddStorageRgPruned(static_cast<int64_t>(
                                        tz_num_rgs - probe_surv_rgs.size()));
                                }
                            }

                            // Path 3A: 3-phase `.tzdb` late materialization when secondary filter
                            // fits comfortably within the point-chunk cache budget (<= 192 MiB and
                            // <= 128 RGs, or no extra secondary LIKE column and <= 32768 rows).
                            // Reuses GPU-emitted key strings directly and fetches MIN/COUNT(DISTINCT)
                            // strictly for the Top-(offset+limit) winning groups' rows!
                            const bool use_key_pool_tz =
                                (key_pool.Size() == static_cast<size_t>(probe_got));
                            const bool tz_3phase_eligible =
                                rg_map_ok && !probe_surv_rgs.empty() && use_key_pool_tz &&
                                ((!sf_like2 && probe_got <= 32768u) ||
                                 (probe_surv_rgs.size() <= 128u &&
                                  l2_uncomp_bytes <= (192ULL << 20)));

                            if (tz_3phase_eligible) {
                                bool p3_ok = true;
                                std::vector<uint32_t> surv_indices;
                                std::vector<std::string> cached_l2_strs;
                                std::vector<uint8_t> cached_l2_nulls;
                                const bool l2_aliased_m0 =
                                    (sf_like2 && num_min >= 1 && m0_cidx == l2_cidx);
                                const bool l2_aliased_m1 =
                                    (sf_like2 && num_min >= 2 && m1_cidx == l2_cidx);
                                const bool keep_l2_vals = (l2_aliased_m0 || l2_aliased_m1);

                                if (sf_like2) {
                                    if (l2_cidx == key_cidx) {
                                        surv_indices.reserve(static_cast<size_t>(probe_got));
                                        for (uint32_t i = 0u; i < probe_got; ++i) {
                                            if (key_pool.nulls[i]) continue;
                                            const char *kp =
                                                (key_pool.lens[i] > 0u)
                                                    ? (key_pool.bytes.data() + key_pool.offs[i])
                                                    : nullptr;
                                            const bool hit = GpuStrGroupContainsBytes(
                                                kp, key_pool.lens[i], l2_pat, l2_plen);
                                            if (l2_neg ? hit : !hit) continue;
                                            surv_indices.push_back(i);
                                        }
                                    } else {
                                        std::vector<uint32_t> l2_cids(1u, l2_cidx);
                                        vector<LogicalType> l2_types(1u, LogicalType::VARCHAR);
                                        DataChunk l2_chunk;
                                        l2_chunk.Initialize(ctx.client, l2_types);
                                        UnifiedVectorFormat l2_uf;
                                        surv_indices.reserve(static_cast<size_t>(probe_got));
                                        if (keep_l2_vals) {
                                            cached_l2_strs.resize(static_cast<size_t>(probe_got));
                                            cached_l2_nulls.assign(static_cast<size_t>(probe_got),
                                                                   1u);
                                        }
                                        for (uint32_t pos = 0u; p3_ok && pos < probe_got;) {
                                            const idx_t bn = static_cast<idx_t>(std::min<uint32_t>(
                                                static_cast<uint32_t>(STANDARD_VECTOR_SIZE),
                                                probe_got - pos));
                                            std::vector<uint32_t> batch_rids(
                                                static_cast<size_t>(bn));
                                            for (idx_t j = 0; j < bn; ++j) {
                                                batch_rids[static_cast<size_t>(j)] =
                                                    probe_rids[pos + static_cast<uint32_t>(j)];
                                            }
                                            l2_chunk.Reset();
                                            std::string ferr;
                                            if (!tz_late->FetchRowsByIds(batch_rids, l2_cids,
                                                                         l2_chunk, ferr) ||
                                                l2_chunk.size() != bn) {
                                                p3_ok = false;
                                                break;
                                            }
                                            l2_chunk.data[0].ToUnifiedFormat(bn, l2_uf);
                                            const bool all_v = l2_uf.validity.AllValid();
                                            const string_t *sptr =
                                                UnifiedVectorFormat::GetData<string_t>(l2_uf);
                                            for (idx_t j = 0; j < bn; ++j) {
                                                const idx_t sj = l2_uf.sel->get_index(j);
                                                if (!all_v && !l2_uf.validity.RowIsValid(sj)) {
                                                    continue;
                                                }
                                                const string_t &sv = sptr[sj];
                                                const size_t slen =
                                                    static_cast<size_t>(sv.GetSize());
                                                const bool hit = GpuStrGroupContainsBytes(
                                                    sv.GetData(), slen, l2_pat, l2_plen);
                                                if (l2_neg ? hit : !hit) continue;
                                                const uint32_t pidx =
                                                    pos + static_cast<uint32_t>(j);
                                                surv_indices.push_back(pidx);
                                                if (keep_l2_vals) {
                                                    cached_l2_nulls[pidx] = 0u;
                                                    if (slen > 0u) {
                                                        cached_l2_strs[pidx].assign(sv.GetData(),
                                                                                    slen);
                                                    }
                                                }
                                            }
                                            pos += static_cast<uint32_t>(bn);
                                        }
                                    }
                                } else {
                                    surv_indices.resize(static_cast<size_t>(probe_got));
                                    for (uint32_t i = 0u; i < probe_got; ++i) surv_indices[i] = i;
                                }

                                if (p3_ok) {
                                    // Group survivors by GPU-emitted key_pool strings with intrusive
                                    // row lists, then pick ONLY Top-[offset..offset+limit) groups.
                                    struct TzGrpRec {
                                        uint32_t rep;
                                        uint64_t count;
                                        int32_t head;
                                    };
                                    std::unordered_map<GpuStrGroupLateMatKey, size_t,
                                                       GpuStrGroupLateMatKeyHash>
                                        gmap;
                                    gmap.reserve(std::min<size_t>(surv_indices.size(), 16384u) +
                                                 16u);
                                    std::vector<TzGrpRec> glist;
                                    glist.reserve(std::min<size_t>(surv_indices.size(), 16384u) +
                                                  16u);
                                    std::vector<int32_t> row_next(static_cast<size_t>(probe_got),
                                                                  -1);
                                    for (size_t si = 0u; si < surv_indices.size(); ++si) {
                                        const uint32_t pidx = surv_indices[si];
                                        GpuStrGroupLateMatKey gk;
                                        gk.is_null = (key_pool.nulls[pidx] != 0u);
                                        if (!gk.is_null && key_pool.lens[pidx] > 0u) {
                                            gk.val.assign(key_pool.bytes.data() +
                                                              key_pool.offs[pidx],
                                                          key_pool.lens[pidx]);
                                        }
                                        auto it = gmap.find(gk);
                                        if (it == gmap.end()) {
                                            const size_t gid = glist.size();
                                            gmap.emplace(std::move(gk), gid);
                                            TzGrpRec rec;
                                            rec.rep = pidx;
                                            rec.count = 1ULL;
                                            rec.head = static_cast<int32_t>(pidx);
                                            glist.push_back(rec);
                                        } else {
                                            TzGrpRec &rec = glist[it->second];
                                            rec.count += 1ULL;
                                            row_next[pidx] = rec.head;
                                            rec.head = static_cast<int32_t>(pidx);
                                        }
                                    }

                                    auto gcmp = [&](const TzGrpRec &a, const TzGrpRec &b) -> bool {
                                        if (a.count != b.count) return a.count > b.count;
                                        const bool an = (key_pool.nulls[a.rep] != 0u);
                                        const bool bn = (key_pool.nulls[b.rep] != 0u);
                                        if (an != bn) return !an;
                                        if (an) return false;
                                        const char *ap =
                                            (key_pool.lens[a.rep] > 0u)
                                                ? (key_pool.bytes.data() + key_pool.offs[a.rep])
                                                : nullptr;
                                        const char *bp =
                                            (key_pool.lens[b.rep] > 0u)
                                                ? (key_pool.bytes.data() + key_pool.offs[b.rep])
                                                : nullptr;
                                        return GpuStrGroupBytesLess(ap, key_pool.lens[a.rep], bp,
                                                                    key_pool.lens[b.rep]);
                                    };
                                    const size_t w_end = std::min<size_t>(
                                        static_cast<size_t>(spec.window), glist.size());
                                    if (w_end < glist.size()) {
                                        std::partial_sort(
                                            glist.begin(),
                                            glist.begin() + static_cast<std::ptrdiff_t>(w_end),
                                            glist.end(), gcmp);
                                    } else {
                                        std::sort(glist.begin(), glist.end(), gcmp);
                                    }

                                    const size_t w_begin = std::min<size_t>(
                                        static_cast<size_t>(p.grouped_offset), w_end);
                                    const size_t w_cnt = (w_end > w_begin) ? (w_end - w_begin) : 0u;
                                    emitted.clear();
                                    emitted.resize(w_cnt);
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        const TzGrpRec &rec = glist[w_begin + w];
                                        emitted[w].key_null = (key_pool.nulls[rec.rep] != 0u);
                                        if (!emitted[w].key_null && key_pool.lens[rec.rep] > 0u) {
                                            emitted[w].key.assign(key_pool.bytes.data() +
                                                                      key_pool.offs[rec.rep],
                                                                  key_pool.lens[rec.rep]);
                                        }
                                        emitted[w].count = rec.count;
                                        emitted[w].min0_null = true;
                                        emitted[w].min1_null = true;
                                        emitted[w].distinct_cnt = 0ULL;
                                    }

                                    const bool need_m0_fetch =
                                        (num_min >= 1) && !l2_aliased_m0 && (m0_cidx != key_cidx);
                                    const bool need_m1_fetch =
                                        (num_min >= 2) && !l2_aliased_m1 && (m1_cidx != key_cidx) &&
                                        (!need_m0_fetch || m1_cidx != m0_cidx);
                                    const bool need_dist_fetch =
                                        (dist_idx != DConstants::INVALID_INDEX);

                                    // Fill MINs aliased to key_pool or cached l2 without extra I/O!
                                    for (size_t w = 0u; w < w_cnt; ++w) {
                                        const TzGrpRec &rec = glist[w_begin + w];
                                        if (num_min >= 1 && m0_cidx == key_cidx) {
                                            emitted[w].min0_null = emitted[w].key_null;
                                            emitted[w].min0 = emitted[w].key;
                                        }
                                        if (num_min >= 2 && m1_cidx == key_cidx) {
                                            emitted[w].min1_null = emitted[w].key_null;
                                            emitted[w].min1 = emitted[w].key;
                                        }
                                        if (l2_aliased_m0 || l2_aliased_m1) {
                                            for (int32_t cur = rec.head; cur >= 0;
                                                 cur = row_next[static_cast<size_t>(cur)]) {
                                                if (cached_l2_nulls[static_cast<size_t>(cur)]) {
                                                    continue;
                                                }
                                                const std::string &sv =
                                                    cached_l2_strs[static_cast<size_t>(cur)];
                                                if (l2_aliased_m0 &&
                                                    (emitted[w].min0_null ||
                                                     GpuStrGroupBytesLess(
                                                         sv.data(), sv.size(),
                                                         emitted[w].min0.data(),
                                                         emitted[w].min0.size()))) {
                                                    emitted[w].min0_null = false;
                                                    emitted[w].min0 = sv;
                                                }
                                                if (l2_aliased_m1 &&
                                                    (emitted[w].min1_null ||
                                                     GpuStrGroupBytesLess(
                                                         sv.data(), sv.size(),
                                                         emitted[w].min1.data(),
                                                         emitted[w].min1.size()))) {
                                                    emitted[w].min1_null = false;
                                                    emitted[w].min1 = sv;
                                                }
                                            }
                                        }
                                    }

                                    // Phase 4: fetch unloaded payload columns ONLY for winning rows!
                                    if (w_cnt > 0u &&
                                        (need_m0_fetch || need_m1_fetch || need_dist_fetch)) {
                                        std::vector<GpuStrGroupWinRowRef> win_refs;
                                        for (size_t w = 0u; w < w_cnt; ++w) {
                                            for (int32_t cur = glist[w_begin + w].head; cur >= 0;
                                                 cur = row_next[static_cast<size_t>(cur)]) {
                                                GpuStrGroupWinRowRef wr;
                                                wr.row_id = probe_rids[static_cast<size_t>(cur)];
                                                wr.win_grp = static_cast<uint32_t>(w);
                                                win_refs.push_back(wr);
                                            }
                                        }
                                        std::sort(win_refs.begin(), win_refs.end());
                                        std::vector<uint32_t> p4_cids;
                                        vector<LogicalType> p4_types;
                                        idx_t p4_m0 = DConstants::INVALID_INDEX;
                                        idx_t p4_m1 = DConstants::INVALID_INDEX;
                                        idx_t p4_dist = DConstants::INVALID_INDEX;
                                        if (need_m0_fetch) {
                                            p4_m0 = static_cast<idx_t>(p4_cids.size());
                                            p4_cids.push_back(m0_cidx);
                                            p4_types.push_back(LogicalType::VARCHAR);
                                        }
                                        if (need_m1_fetch) {
                                            p4_m1 = static_cast<idx_t>(p4_cids.size());
                                            p4_cids.push_back(m1_cidx);
                                            p4_types.push_back(LogicalType::VARCHAR);
                                        }
                                        if (need_dist_fetch) {
                                            p4_dist = static_cast<idx_t>(p4_cids.size());
                                            p4_cids.push_back(dist_cidx);
                                            p4_types.push_back(dist_type);
                                        }
                                        DataChunk p4_chunk;
                                        p4_chunk.Initialize(ctx.client, p4_types);
                                        std::vector<UnifiedVectorFormat> p4_ufs(p4_cids.size());
                                        std::vector<std::vector<int64_t>> gvals(
                                            need_dist_fetch ? w_cnt : 0u);
                                        const uint32_t n_win =
                                            static_cast<uint32_t>(win_refs.size());
                                        for (uint32_t pos = 0u; p3_ok && pos < n_win;) {
                                            const idx_t bn = static_cast<idx_t>(std::min<uint32_t>(
                                                static_cast<uint32_t>(STANDARD_VECTOR_SIZE),
                                                n_win - pos));
                                            std::vector<uint32_t> batch_rids(
                                                static_cast<size_t>(bn));
                                            for (idx_t j = 0; j < bn; ++j) {
                                                batch_rids[static_cast<size_t>(j)] =
                                                    win_refs[pos + static_cast<uint32_t>(j)].row_id;
                                            }
                                            p4_chunk.Reset();
                                            std::string ferr;
                                            if (!tz_late->FetchRowsByIds(batch_rids, p4_cids,
                                                                         p4_chunk, ferr) ||
                                                p4_chunk.size() != bn) {
                                                p3_ok = false;
                                                break;
                                            }
                                            for (size_t s = 0u; s < p4_cids.size(); ++s) {
                                                p4_chunk.data[s].ToUnifiedFormat(bn, p4_ufs[s]);
                                            }
                                            const string_t *m0s =
                                                need_m0_fetch
                                                    ? UnifiedVectorFormat::GetData<string_t>(
                                                          p4_ufs[p4_m0])
                                                    : nullptr;
                                            const string_t *m1s =
                                                need_m1_fetch
                                                    ? UnifiedVectorFormat::GetData<string_t>(
                                                          p4_ufs[p4_m1])
                                                    : nullptr;
                                            for (idx_t j = 0; j < bn; ++j) {
                                                const size_t w = static_cast<size_t>(
                                                    win_refs[pos + static_cast<uint32_t>(j)]
                                                        .win_grp);
                                                if (need_m0_fetch) {
                                                    const idx_t sj =
                                                        p4_ufs[p4_m0].sel->get_index(j);
                                                    if (p4_ufs[p4_m0].validity.AllValid() ||
                                                        p4_ufs[p4_m0].validity.RowIsValid(sj)) {
                                                        const string_t &sv = m0s[sj];
                                                        const size_t slen =
                                                            static_cast<size_t>(sv.GetSize());
                                                        if (emitted[w].min0_null ||
                                                            GpuStrGroupBytesLess(
                                                                sv.GetData(), slen,
                                                                emitted[w].min0.data(),
                                                                emitted[w].min0.size())) {
                                                            emitted[w].min0_null = false;
                                                            emitted[w].min0.assign(sv.GetData(),
                                                                                   slen);
                                                        }
                                                    }
                                                }
                                                if (need_m1_fetch) {
                                                    const idx_t sj =
                                                        p4_ufs[p4_m1].sel->get_index(j);
                                                    if (p4_ufs[p4_m1].validity.AllValid() ||
                                                        p4_ufs[p4_m1].validity.RowIsValid(sj)) {
                                                        const string_t &sv = m1s[sj];
                                                        const size_t slen =
                                                            static_cast<size_t>(sv.GetSize());
                                                        if (emitted[w].min1_null ||
                                                            GpuStrGroupBytesLess(
                                                                sv.GetData(), slen,
                                                                emitted[w].min1.data(),
                                                                emitted[w].min1.size())) {
                                                            emitted[w].min1_null = false;
                                                            emitted[w].min1.assign(sv.GetData(),
                                                                                   slen);
                                                        }
                                                    }
                                                }
                                                if (need_dist_fetch) {
                                                    const idx_t dj =
                                                        p4_ufs[p4_dist].sel->get_index(j);
                                                    if (p4_ufs[p4_dist].validity.AllValid() ||
                                                        p4_ufs[p4_dist].validity.RowIsValid(dj)) {
                                                        gvals[w].push_back(
                                                            GpuStrGroupReadFixedUnified(
                                                                p4_ufs[p4_dist], dj, dist_type));
                                                    }
                                                }
                                            }
                                            pos += static_cast<uint32_t>(bn);
                                        }
                                        if (p3_ok && need_m0_fetch && num_min >= 2 &&
                                            m1_cidx == m0_cidx) {
                                            for (size_t w = 0u; w < w_cnt; ++w) {
                                                emitted[w].min1_null = emitted[w].min0_null;
                                                emitted[w].min1 = emitted[w].min0;
                                            }
                                        }
                                        if (p3_ok && need_dist_fetch) {
                                            for (size_t w = 0u; w < w_cnt; ++w) {
                                                std::sort(gvals[w].begin(), gvals[w].end());
                                                emitted[w].distinct_cnt = static_cast<uint64_t>(
                                                    std::unique(gvals[w].begin(), gvals[w].end()) -
                                                    gvals[w].begin());
                                            }
                                        }
                                    }

                                    if (p3_ok) {
                                        executed = true;
                                        emitted_already_sliced = true;
                                        late_mat_used = true;
                                        late_mat_probe_got = probe_got;
                                        late_ok = true;
                                    }
                                }
                            }

                            // Path 3B: Predicate-first GPU sparse-RG execution only when surviving
                            // RGs are genuinely sparse (<= 64 RGs and <= 25% of table); wider RG
                            // spreads stream directly via full-column double-buffered compression.
                            if (!executed && rg_map_ok && !probe_surv_rgs.empty() &&
                                probe_surv_rgs.size() <= 64u &&
                                probe_surv_rgs.size() * 4ULL <=
                                    static_cast<uint64_t>(tz_num_rgs)) {
                                if (run_sparse_contains(probe_surv_rgs)) {
                                    executed = true;
                                    late_mat_used = true;
                                    late_mat_probe_got = probe_got;
                                    late_ok = true;
                                }
                            }
                        } else {
                            // Clean generic fallback via dt.GetStorage().Fetch for non-tzdb tables.
                            typedef std::unordered_map<GpuStrGroupLateMatKey, GpuStrGroupLateMatAcc,
                                                       GpuStrGroupLateMatKeyHash>
                                LateGroupMap;
                            LateGroupMap merged_groups;
                            vector<StorageIndex> fetch_col_ids;
                            vector<LogicalType> fetch_types;
                            std::unordered_map<uint32_t, idx_t> cidx_to_slot;
                            auto add_fetch_col = [&](const StorageIndex &si,
                                                     const LogicalType &lt) -> idx_t {
                                const uint32_t cidx = static_cast<uint32_t>(si.GetPrimaryIndex());
                                std::unordered_map<uint32_t, idx_t>::const_iterator it =
                                    cidx_to_slot.find(cidx);
                                if (it != cidx_to_slot.end()) {
                                    return it->second;
                                }
                                const idx_t slot = static_cast<idx_t>(fetch_col_ids.size());
                                fetch_col_ids.push_back(si);
                                fetch_types.push_back(lt);
                                cidx_to_slot[cidx] = slot;
                                return slot;
                            };
                            const idx_t key_slot = add_fetch_col(key_si, LogicalType::VARCHAR);
                            const idx_t l2_slot =
                                sf_like2 ? add_fetch_col(l2_si, LogicalType::VARCHAR)
                                         : DConstants::INVALID_INDEX;
                            const idx_t m0_slot =
                                (num_min >= 1) ? add_fetch_col(m0_si, LogicalType::VARCHAR)
                                               : DConstants::INVALID_INDEX;
                            const idx_t m1_slot =
                                (num_min >= 2) ? add_fetch_col(m1_si, LogicalType::VARCHAR)
                                               : DConstants::INVALID_INDEX;
                            const idx_t dist_slot =
                                (dist_idx != DConstants::INVALID_INDEX)
                                    ? add_fetch_col(dist_si, dist_type)
                                    : DConstants::INVALID_INDEX;

                            ColumnFetchState fetch_state;
                            DataChunk fetch_chunk;
                            fetch_chunk.Initialize(ctx.client, fetch_types);
                            std::vector<UnifiedVectorFormat> ufs(fetch_col_ids.size());
                            std::vector<uint8_t> all_valids(fetch_col_ids.size(), 0u);
                            bool fetch_ok = true;

                            for (uint32_t pos = 0u; fetch_ok && pos < probe_got;) {
                                const idx_t bn = static_cast<idx_t>(std::min<uint32_t>(
                                    static_cast<uint32_t>(STANDARD_VECTOR_SIZE), probe_got - pos));
                                fetch_chunk.Reset();
                                Vector rowid_vec(LogicalType::ROW_TYPE, bn);
                                row_t *rdata = FlatVector::GetData<row_t>(rowid_vec);
                                for (idx_t j = 0; j < bn; ++j) {
                                    rdata[j] = static_cast<row_t>(
                                        probe_rids[pos + static_cast<uint32_t>(j)]);
                                }
                                dt.GetStorage().Fetch(tx, fetch_chunk, fetch_col_ids, rowid_vec, bn,
                                                      fetch_state);
                                if (fetch_chunk.size() != bn) {
                                    fetch_ok = false;
                                    break;
                                }
                                for (size_t s = 0; s < fetch_col_ids.size(); ++s) {
                                    fetch_chunk.data[s].ToUnifiedFormat(bn, ufs[s]);
                                    all_valids[s] = ufs[s].validity.AllValid() ? 1u : 0u;
                                }
                                const string_t *key_strs =
                                    UnifiedVectorFormat::GetData<string_t>(ufs[key_slot]);
                                const string_t *l2_strs =
                                    sf_like2 ? UnifiedVectorFormat::GetData<string_t>(ufs[l2_slot])
                                             : nullptr;
                                const string_t *m0_strs =
                                    (num_min >= 1)
                                        ? UnifiedVectorFormat::GetData<string_t>(ufs[m0_slot])
                                        : nullptr;
                                const string_t *m1_strs =
                                    (num_min >= 2)
                                        ? UnifiedVectorFormat::GetData<string_t>(ufs[m1_slot])
                                        : nullptr;

                                for (idx_t j = 0; j < bn; ++j) {
                                    if (sf_like2) {
                                        const idx_t l2j = ufs[l2_slot].sel->get_index(j);
                                        if (!all_valids[l2_slot] &&
                                            !ufs[l2_slot].validity.RowIsValid(l2j)) {
                                            continue;
                                        }
                                        const string_t &l2sv = l2_strs[l2j];
                                        const bool hit = GpuStrGroupContainsBytes(
                                            l2sv.GetData(), static_cast<size_t>(l2sv.GetSize()),
                                            l2_pat, l2_plen);
                                        if (l2_neg ? hit : !hit) continue;
                                    }
                                    GpuStrGroupLateMatKey gkey;
                                    const idx_t kj = ufs[key_slot].sel->get_index(j);
                                    if (!all_valids[key_slot] &&
                                        !ufs[key_slot].validity.RowIsValid(kj)) {
                                        gkey.is_null = true;
                                    } else {
                                        gkey.is_null = false;
                                        const string_t &ksv = key_strs[kj];
                                        const size_t klen = static_cast<size_t>(ksv.GetSize());
                                        if (klen > 0u) gkey.val.assign(ksv.GetData(), klen);
                                    }
                                    GpuStrGroupLateMatAcc &acc = merged_groups[gkey];
                                    acc.count += 1ULL;
                                    if (num_min >= 1) {
                                        const idx_t m0j = ufs[m0_slot].sel->get_index(j);
                                        if (all_valids[m0_slot] ||
                                            ufs[m0_slot].validity.RowIsValid(m0j)) {
                                            const string_t &sv = m0_strs[m0j];
                                            const size_t slen = static_cast<size_t>(sv.GetSize());
                                            if (!acc.min0_valid ||
                                                GpuStrGroupBytesLess(sv.GetData(), slen,
                                                                     acc.min0.data(),
                                                                     acc.min0.size())) {
                                                acc.min0_valid = true;
                                                acc.min0.assign(sv.GetData(), slen);
                                            }
                                        }
                                    }
                                    if (num_min >= 2) {
                                        const idx_t m1j = ufs[m1_slot].sel->get_index(j);
                                        if (all_valids[m1_slot] ||
                                            ufs[m1_slot].validity.RowIsValid(m1j)) {
                                            const string_t &sv = m1_strs[m1j];
                                            const size_t slen = static_cast<size_t>(sv.GetSize());
                                            if (!acc.min1_valid ||
                                                GpuStrGroupBytesLess(sv.GetData(), slen,
                                                                     acc.min1.data(),
                                                                     acc.min1.size())) {
                                                acc.min1_valid = true;
                                                acc.min1.assign(sv.GetData(), slen);
                                            }
                                        }
                                    }
                                    if (dist_idx != DConstants::INVALID_INDEX) {
                                        const idx_t dj = ufs[dist_slot].sel->get_index(j);
                                        if (all_valids[dist_slot] ||
                                            ufs[dist_slot].validity.RowIsValid(dj)) {
                                            acc.dist_set.insert(GpuStrGroupReadFixedUnified(
                                                ufs[dist_slot], dj, dist_type));
                                        }
                                    }
                                }
                                pos += static_cast<uint32_t>(bn);
                            }
                            if (fetch_ok) {
                                emitted.clear();
                                emitted.reserve(merged_groups.size());
                                for (LateGroupMap::iterator it = merged_groups.begin();
                                     it != merged_groups.end(); ++it) {
                                    GpuStrGroupContainsRow row;
                                    row.key_null = it->first.is_null;
                                    if (!row.key_null) row.key = it->first.val;
                                    row.min0_null = !it->second.min0_valid;
                                    if (!row.min0_null) row.min0 = std::move(it->second.min0);
                                    row.min1_null = !it->second.min1_valid;
                                    if (!row.min1_null) row.min1 = std::move(it->second.min1);
                                    row.count = it->second.count;
                                    row.distinct_cnt =
                                        static_cast<uint64_t>(it->second.dist_set.size());
                                    emitted.push_back(std::move(row));
                                }
                                std::sort(emitted.begin(), emitted.end(),
                                          GpuStrGroupContainsRowLess());
                                executed = true;
                                late_mat_used = true;
                                late_mat_probe_got = probe_got;
                            }
                        }
                    }
                }
            }
        }

        if (!executed) {
            std::unordered_set<uint32_t> loaded_str;
            loaded_str.insert(key_cidx);
            loaded_str.insert(l1_cidx);
            std::vector<StorageIndex> extra_str_cols;
            if (sf_like2 && loaded_str.insert(l2_cidx).second) {
                extra_str_cols.push_back(l2_si);
            }
            if (num_min >= 1 && loaded_str.insert(m0_cidx).second) {
                extra_str_cols.push_back(m0_si);
            }
            if (num_min >= 2 && loaded_str.insert(m1_cidx).second) {
                extra_str_cols.push_back(m1_si);
            }
            std::vector<GpuFixedCompColSpec> extra_fixed_cols;
            if (dist_idx != DConstants::INVALID_INDEX) {
                extra_fixed_cols.push_back(GpuFixedCompColSpec(dist_si, dist_type));
            }
            if (!extra_str_cols.empty() || !extra_fixed_cols.empty()) {
                if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, extra_fixed_cols,
                                               extra_str_cols, store)) {
                    return false;
                }
            }

            emitted.clear();
            const int rc = store->res_contains_grouped_agg(&spec, GpuStrGroupContainsEmitCb, &emitted);
            if (rc != 0) return false;
            executed = true;
        }
    }

    const idx_t begin = emitted_already_sliced
                            ? static_cast<idx_t>(0)
                            : std::min<idx_t>(static_cast<idx_t>(p.grouped_offset), emitted.size());
    const idx_t end = emitted_already_sliced
                          ? static_cast<idx_t>(emitted.size())
                          : std::min<idx_t>(begin + static_cast<idx_t>(p.grouped_limit),
                                            emitted.size());
    out.SetCardinality(end - begin);
    for (idx_t i = begin; i < end; ++i) {
        const GpuStrGroupContainsRow &r = emitted[i];
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            const idx_t src = p.grouped_output_sources[col];
            Value val;
            if (src == 0) {
                val = r.key_null ? Value(LogicalType::VARCHAR) : Value(r.key);
            } else if (src == 1 + cnt_idx) {
                val = Value::BIGINT(static_cast<int64_t>(r.count));
            } else if (dist_idx != DConstants::INVALID_INDEX && src == 1 + dist_idx) {
                val = Value::BIGINT(static_cast<int64_t>(r.distinct_cnt));
            } else if (num_min >= 1 && src == 1 + min_agg_idx[0]) {
                val = r.min0_null ? Value(LogicalType::VARCHAR) : Value(r.min0);
            } else if (num_min >= 2 && src == 1 + min_agg_idx[1]) {
                val = r.min1_null ? Value(LogicalType::VARCHAR) : Value(r.min1);
            }
            out.SetValue(col, i - begin, std::move(val));
        }
    }
    if (trace_en) {
        std::fprintf(stderr,
                     "TQEX_RES_STRING_GROUPED_CONTAINS rows=%llu l2=%d nmin=%d dist=%d ne=%d "
                     "late_mat=%d probe_got=%u n_win=%u ms(s1=%.2f ens=%.2f gpu=%.2f l2=%.2f "
                     "grp=%.2f m0=%.2f m1=%.2f dist=%.2f tot=%.2f)\n",
                     static_cast<unsigned long long>(end - begin), sf_like2 ? 1 : 0, num_min,
                     dist_idx != DConstants::INVALID_INDEX ? 1 : 0, sf_key ? 1 : 0,
                     late_mat_used ? 1 : 0, static_cast<unsigned>(late_mat_probe_got),
                     static_cast<unsigned>(n_win_trace), ms_stage1, ms_ensure, ms_gpu_probe, ms_l2,
                     ms_group, ms_m0, ms_m1, ms_dist, ts_ms(t_start, ts_now()));
    }
    (void)state;
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
