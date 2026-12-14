// SPDX-License-Identifier: Apache-2.0
// Standalone fused string length average Top-N scan TU (strict -std=c++11).
#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

bool FusedLenTableFilterIsNonEmptyString(const TableFilter &tf) {
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && FusedLenTableFilterIsNonEmptyString(*opt.child_filter);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        const TableFilter *found = nullptr;
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            const auto &ch = conj.child_filters[i];
            if (!ch)
                continue;
            if (ch->filter_type == TableFilterType::IS_NOT_NULL)
                continue;
            if (found)
                return false;
            found = ch.get();
        }
        return found && FusedLenTableFilterIsNonEmptyString(*found);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON)
        return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL && !cmp.constant.IsNull() &&
           cmp.constant.type() == LogicalType::VARCHAR &&
           cmp.constant.GetValue<string>().empty();
}

} // namespace

bool TryFusedLengths(ExecutionContext &ctx, const NativePlan &p,
                     TqexExecutionSourceStateShared &state, DataChunk &out) {
    using namespace tqex_length_avg;
    NativePreparedAvgWindowShape shape;
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !TryGetPreparedAvgWindowShape(p, shape, true) || state.resident_cache_hit ||
        p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.scan->projection_ids.empty() || !p.filter_clauses.empty() || p.filter_program ||
        p.fused_expression_program || p.string_filters.size() != 1 || p.grouped_limit > FLWindow)
        return false;
    const auto key_type = p.grouped_keys[0].logical_type;
    if (key_type != LogicalType::TINYINT && key_type != LogicalType::SMALLINT &&
        key_type != LogicalType::INTEGER && key_type != LogicalType::BIGINT)
        return false;
    auto &f = p.string_filters[0];
    if (f.kind != TQEX_STRING_PREDICATE_NE || f.negate || !f.literal.empty() ||
        f.input_index != p.string_transforms[0].input_index)
        return false;
    auto &scan = *p.scan;
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || TqexGetTableTotalRows(ctx.client, bind.table) > (1ULL << 27))
        return false;
    const bool byte_length = p.string_transforms[0].kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH;
#ifdef TQEX_PACKED_VARCHAR_130
    if (!scan.column_ids[shape.spec.key_slot].IsVirtualColumn() &&
        !scan.column_ids[shape.spec.value_slot].IsVirtualColumn()) {
        bool filters_ok = !ScanFiltersPushed(p);
        if (!filters_ok && scan.table_filters->filters.size() == 1) {
            const auto &tf_entry = *scan.table_filters->filters.begin();
            if (tf_entry.first == shape.spec.value_slot) {
                filters_ok = FusedLenTableFilterIsNonEmptyString(*tf_entry.second);
            }
        }
        if (filters_ok) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            const uint64_t total_rows = TqexGetTableTotalRows(ctx.client, dt);
            const unsigned win = static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
            const auto *store = NativeAggregateBackend::IsFastScanReadyNow()
                                    ? p.aggregate_backend.Metadata()->GpuColumnStoreAPI()
                                    : nullptr;
            const bool has_len_avg_op =
                (store == nullptr) || (store->res_fixed_len_avg_topn_v2 != nullptr ||
                                       (byte_length && store->res_fixed_len_avg_topn != nullptr));
            if (has_len_avg_op && win > 0u && total_rows > 0 && TqexGpuStoreEnabled() &&
                TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
                const StorageIndex key_si =
                    ResolveLateFetchStorageIndex(dt, scan.column_ids[shape.spec.key_slot]);
                const StorageIndex str_si =
                    ResolveLateFetchStorageIndex(dt, scan.column_ids[shape.spec.value_slot]);
                const uint32_t key_cidx = static_cast<uint32_t>(key_si.GetPrimaryIndex());
                const uint32_t str_cidx = static_cast<uint32_t>(str_si.GetPrimaryIndex());
                const uint64_t th = TqexGpuTableHash(dt);

                auto emit_len_avg_rows = [&](const std::vector<tqex_gpu_store::FixedLenAvgRow> &res_rows,
                                             unsigned res_n, const char *trace_tag) {
                    const unsigned begin =
                        std::min<unsigned>(static_cast<unsigned>(p.grouped_offset), res_n);
                    const unsigned end = std::min<unsigned>(
                        begin + static_cast<unsigned>(p.grouped_limit), res_n);
                    out.SetCardinality(end - begin);
                    for (unsigned i = begin; i < end; ++i) {
                        const auto &r = res_rows[i];
                        for (idx_t c = 0; c < p.types.size(); ++c) {
                            const auto src = p.grouped_output_sources[c];
                            out.SetValue(
                                c, i - begin,
                                src == 0 ? (r.is_null ? Value(key_type)
                                                      : GroupedKeyValue(key_type, r.key))
                                : src == 1 + shape.avg_aggregate_index
                                    ? Value::DOUBLE(double(r.len_sum) / double(r.count))
                                    : Value::BIGINT(static_cast<int64_t>(r.count)));
                        }
                    }
                    if (std::getenv("TQEX_LENGTH_AVG_TRACE")) {
                        std::fprintf(stderr, "TQEX_RES_FIXED_LEN_AVG rows=%u mode=%s path=%s\n",
                                     end - begin, byte_length ? "bytes" : "utf8", trace_tag);
                    }
                    if (state.hook_state_ref) {
                        state.hook_state_ref->RecordExecutionPath(
                            "fused", "grouped_fixed_length_avg_topn");
                    }
                };

                // Substream LENGTH/OCTET_LENGTH-only fast path for `.tzdb`:
                // When the full VARCHAR column is NOT yet resident in VRAM, read ONLY dict_ends +
                // codes for every 7-bit ASCII RG (skipping 100% of dict_bytes, ~80% of bytes on
                // disk!), and for any non-ASCII RG when UTF-8 char length is requested, read
                // dict_bytes ONLY for that RG and count UTF-8 codepoints once per unique dict entry.
                const bool full_str_resident =
                    (store != nullptr &&
                     store->has_col({th, total_rows, str_cidx, 0u}) != tqex_gpu_store::COL_ABSENT);
                if (!full_str_resident) {
                    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx.client, dt)) {
                        if (str_cidx < tz->num_cols() && key_cidx < tz->num_cols()) {
                            const uint32_t len_u16_cidx =
                                (byte_length ? 0x80000000u : 0xA0000000u) | str_cidx;
                            const uint32_t len_i32_cidx =
                                (byte_length ? 0x40000000u : 0x60000000u) | str_cidx;

                            // Hot hit 1: compact u16 length buffer already in GpuColumnStore.
                            if (store != nullptr &&
                                store->has_col({th, total_rows, len_u16_cidx, 0u}) ==
                                    tqex_gpu_store::COL_VARCHAR_FLAT &&
                                EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows, key_si,
                                                         key_type, store)) {
                                std::vector<tqex_gpu_store::FixedLenAvgRow> res_rows(win);
                                unsigned res_n = 0u;
                                const int res_rc =
                                    store->res_fixed_len_avg_topn_v2
                                        ? store->res_fixed_len_avg_topn_v2(
                                              th, total_rows, key_cidx, len_u16_cidx,
                                              /*byte_length=*/1, /*filter_nonempty=*/1,
                                              shape.spec.min_activity_count,
                                              shape.spec.descending ? 1 : 0, win, res_rows.data(),
                                              &res_n)
                                        : store->res_fixed_len_avg_topn(
                                              th, total_rows, key_cidx, len_u16_cidx,
                                              /*filter_nonempty=*/1, shape.spec.min_activity_count,
                                              shape.spec.descending ? 1 : 0, win, res_rows.data(),
                                              &res_n);
                                if (res_rc == 0) {
                                    tqex::SetStorageBackend("tzdb");
                                    tqex::SetStorageIoTransport(
                                        tqex::IoTransportKindToName(tz->transport_kind()));
                                    tqex::SetStorageColLayout(tqex_gpu_store::COL_VARCHAR_FLAT);
                                    emit_len_avg_rows(res_rows, res_n, "tzdb_len_u16_hot");
                                    return true;
                                }
                            }

                            // Helper: run GPU grouped multi-agg over (key_cidx, len_i32_cidx > 0)
                            // for wide sparse integer keys (key_span > 524288).
                            auto run_sparse_key_len_i32 = [&]() -> bool {
                                if (!store->res_grouped_fixed_multi_agg) return false;
                                tqex_gpu_store::TqexGpuMultiAggFilter flt;
                                flt.col_id = len_i32_cidx;
                                flt.pred_op = tqex_gpu_store::MA_PRED_GT;
                                flt.val = 0LL;
                                tqex_gpu_store::TqexGpuMultiAggKey gkey;
                                gkey.col_id = key_cidx;
                                gkey.transform = tqex_gpu_store::MA_KEY_IDENTITY;
                                gkey.cmp_val = 0LL;
                                tqex_gpu_store::TqexGpuMultiAggSpec aspec;
                                std::memset(&aspec, 0, sizeof(aspec));
                                aspec.kind = tqex_gpu_store::MA_AGG_SUM_I64;
                                aspec.col_id = len_i32_cidx;
                                static const int kMaxGroups = 262144;
                                std::vector<int64_t> out_k(kMaxGroups);
                                std::vector<uint8_t> out_kn(kMaxGroups);
                                std::vector<uint64_t> out_lo(kMaxGroups);
                                std::vector<int64_t> out_hi(kMaxGroups);
                                std::vector<int64_t> out_cnt(kMaxGroups);
                                int ng = 0;
                                const int rc = store->res_grouped_fixed_multi_agg(
                                    th, total_rows, &flt, 1, &gkey, 1, &aspec, 1, out_k.data(),
                                    out_kn.data(), out_lo.data(), out_hi.data(), out_cnt.data(),
                                    kMaxGroups, &ng);
                                if (rc != 0) return false;
                                std::vector<tqex_gpu_store::FixedLenAvgRow> rows;
                                rows.reserve(static_cast<size_t>(ng));
                                for (int g = 0; g < ng; ++g) {
                                    if (static_cast<uint64_t>(out_cnt[g]) <=
                                        shape.spec.min_activity_count) {
                                        continue;
                                    }
                                    if (out_hi[g] != 0LL) return false;
                                    tqex_gpu_store::FixedLenAvgRow r;
                                    r.key = out_k[g];
                                    r.count = static_cast<uint64_t>(out_cnt[g]);
                                    r.len_sum = out_lo[g];
                                    r.is_null = out_kn[g];
                                    r._pad = 0u;
                                    rows.push_back(r);
                                }
                                std::sort(rows.begin(), rows.end(),
                                          [&](const tqex_gpu_store::FixedLenAvgRow &a,
                                              const tqex_gpu_store::FixedLenAvgRow &b) {
                                              const double aa =
                                                  double(a.len_sum) / double(a.count);
                                              const double bb =
                                                  double(b.len_sum) / double(b.count);
                                              if (aa != bb) {
                                                  return shape.spec.descending ? (aa > bb)
                                                                               : (aa < bb);
                                              }
                                              if (a.is_null != b.is_null) return !a.is_null;
                                              return a.key < b.key;
                                          });
                                const unsigned take =
                                    std::min<unsigned>(win, static_cast<unsigned>(rows.size()));
                                tqex::SetStorageBackend("tzdb");
                                tqex::SetStorageIoTransport(
                                    tqex::IoTransportKindToName(tz->transport_kind()));
                                tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED);
                                emit_len_avg_rows(rows, take, "tzdb_len_i32");
                                return true;
                            };

                            // Hot hit 2: compact i32 length buffer already in GpuColumnStore.
                            if (store != nullptr &&
                                store->has_col({th, total_rows, len_i32_cidx, 0u}) ==
                                    tqex_gpu_store::COL_FIXED &&
                                EnsureGpuFixedCompColumn(ctx.client, dt, th, total_rows, key_si,
                                                         key_type, store) &&
                                run_sparse_key_len_i32()) {
                                return true;
                            }

                            // Cold substream length-only load: O(num_rgs) metadata check first.
                            bool key_has_mm = true;
                            int64_t key_min = std::numeric_limits<int64_t>::max();
                            int64_t key_max = std::numeric_limits<int64_t>::min();
                            const uint32_t n_rgs = tz->rg_count();
                            for (uint32_t rg = 0u; rg < n_rgs; ++rg) {
                                const TzdbChunkDesc &kcd = tz->chunk(key_cidx, rg);
                                if (kcd.row_count > 0u && kcd.validity_mode != TZDB_VAL_ALL_NULL) {
                                    if (!kcd.zone_map.has_min_max) {
                                        key_has_mm = false;
                                    } else {
                                        if (kcd.zone_map.min_i64 < key_min) {
                                            key_min = kcd.zone_map.min_i64;
                                        }
                                        if (kcd.zone_map.max_i64 > key_max) {
                                            key_max = kcd.zone_map.max_i64;
                                        }
                                    }
                                }
                            }
                            const bool key_is_dense =
                                key_has_mm && key_max >= key_min &&
                                (static_cast<uint64_t>(key_max) - static_cast<uint64_t>(key_min)) <
                                    524288ULL;

                            const bool can_u16 =
                                key_is_dense &&
                                (store == nullptr || store->upload_varchar_flat != nullptr);
                            const bool can_i32 =
                                !can_u16 &&
                                (store == nullptr || (store->upload_fixed != nullptr &&
                                                      store->res_grouped_fixed_multi_agg != nullptr));

                            if (can_u16 || can_i32) {
                                // Overlap substream length read + key column pre-read with async GPU init!
                                if (!store) {
                                    NativeAggregateBackend::KickoffAsyncWarmFastScan(0);
                                }
                                std::vector<TzdbVarcharRgLenCodes> rg_lencodes;
                                bool used_substream = false;
                                std::string lerr;
                                bool len_read_ok = false;
                                bool key_ok = false;
                                tqex::TqexStorageStatsState *parent_stats =
                                    tqex::CurrentStorageStatsState();
                                std::thread key_thr([&]() {
                                    tqex::ScopedStorageStatsContext guard(parent_stats);
                                    key_ok = EnsureGpuFixedCompColumn(ctx.client, dt, th,
                                                                      total_rows, key_si, key_type,
                                                                      store);
                                });
                                len_read_ok = tz->ReadVarcharDictLensAndCodesForRgs(
                                    str_cidx, nullptr, 0u, rg_lencodes, used_substream, lerr,
                                    nullptr, /*utf8_char_lengths=*/!byte_length);
                                key_thr.join();
                                p.aggregate_backend.Wait();
                                if (!store) store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
                                const bool store_ready_sub =
                                    store != nullptr &&
                                    ((can_u16 && store->upload_varchar_flat != nullptr &&
                                      (store->res_fixed_len_avg_topn_v2 != nullptr ||
                                       (byte_length && store->res_fixed_len_avg_topn != nullptr))) ||
                                     (can_i32 && store->upload_fixed != nullptr &&
                                      store->res_grouped_fixed_multi_agg != nullptr));

                                if (store_ready_sub && len_read_ok && used_substream && key_ok &&
                                    rg_lencodes.size() == static_cast<size_t>(n_rgs)) {
                                    const size_t hw = static_cast<size_t>(std::max<idx_t>(
                                        1, TaskScheduler::GetScheduler(ctx.client)
                                               .NumberOfThreads()));
                                    const size_t nw = std::min<size_t>(
                                        {hw, static_cast<size_t>(16u), rg_lencodes.size()});
                                    if (can_u16) {
                                        std::vector<uint16_t> row_len(
                                            static_cast<size_t>(total_rows), 0xFFFFu);
                                        std::atomic<bool> u16_ovf(false);
                                        std::atomic<uint64_t> empty_cnt(0ULL);
                                        std::atomic<uint64_t> null_cnt(0ULL);
                                        std::atomic<size_t> next_rg(0u);
                                        auto fill_u16 = [&]() {
                                            uint64_t le = 0ULL, ln = 0ULL;
                                            for (;;) {
                                                const size_t i = next_rg.fetch_add(
                                                    1u, std::memory_order_relaxed);
                                                if (i >= rg_lencodes.size()) break;
                                                const TzdbVarcharRgLenCodes &rg = rg_lencodes[i];
                                                const uint64_t rstart = tz->row_start(rg.rg_idx);
                                                const uint32_t rc = rg.row_count;
                                                uint16_t *dst = row_len.data() + rstart;
                                                const uint32_t *dl = rg.dict_lens.data();
                                                const uint32_t *cd = rg.codes.data();
                                                if (rg.has_null) {
                                                    for (uint32_t r = 0u; r < rc; ++r) {
                                                        const uint32_t c = cd[r];
                                                        if (c == 0u) {
                                                            dst[r] = 0xFFFFu;
                                                            ++ln;
                                                        } else {
                                                            const uint32_t len = dl[c];
                                                            if (len >= 0xFFFFu) {
                                                                u16_ovf.store(
                                                                    true,
                                                                    std::memory_order_relaxed);
                                                                return;
                                                            }
                                                            if (len == 0u) ++le;
                                                            dst[r] = static_cast<uint16_t>(len);
                                                        }
                                                    }
                                                } else {
                                                    for (uint32_t r = 0u; r < rc; ++r) {
                                                        const uint32_t len = dl[cd[r]];
                                                        if (len >= 0xFFFFu) {
                                                            u16_ovf.store(
                                                                true, std::memory_order_relaxed);
                                                            return;
                                                        }
                                                        if (len == 0u) ++le;
                                                        dst[r] = static_cast<uint16_t>(len);
                                                    }
                                                }
                                            }
                                            empty_cnt.fetch_add(le, std::memory_order_relaxed);
                                            null_cnt.fetch_add(ln, std::memory_order_relaxed);
                                        };
                                        if (nw <= 1u) {
                                            fill_u16();
                                        } else {
                                            std::vector<std::thread> ths;
                                            ths.reserve(nw - 1u);
                                            for (size_t w = 1u; w < nw; ++w) {
                                                ths.emplace_back(fill_u16);
                                            }
                                            fill_u16();
                                            for (size_t i = 0u; i < ths.size(); ++i) ths[i].join();
                                        }
                                        if (!u16_ovf.load(std::memory_order_acquire)) {
                                            const uint32_t zero_end = 0u;
                                            const tqex_gpu_store::ColKey lkey{th, total_rows,
                                                                              len_u16_cidx, 0u};
                                            if (store->upload_varchar_flat(
                                                    lkey, nullptr, 0ULL, &zero_end, nullptr, 0u,
                                                    row_len.data(), total_rows,
                                                    empty_cnt.load(std::memory_order_relaxed),
                                                    null_cnt.load(std::memory_order_relaxed)) ==
                                                0) {
                                                std::vector<tqex_gpu_store::FixedLenAvgRow>
                                                    res_rows(win);
                                                unsigned res_n = 0u;
                                                const int res_rc =
                                                    store->res_fixed_len_avg_topn_v2
                                                        ? store->res_fixed_len_avg_topn_v2(
                                                              th, total_rows, key_cidx,
                                                              len_u16_cidx, /*byte_length=*/1,
                                                              /*filter_nonempty=*/1,
                                                              shape.spec.min_activity_count,
                                                              shape.spec.descending ? 1 : 0, win,
                                                              res_rows.data(), &res_n)
                                                        : store->res_fixed_len_avg_topn(
                                                              th, total_rows, key_cidx,
                                                              len_u16_cidx, /*filter_nonempty=*/1,
                                                              shape.spec.min_activity_count,
                                                              shape.spec.descending ? 1 : 0, win,
                                                              res_rows.data(), &res_n);
                                                if (res_rc == 0) {
                                                    tqex::SetStorageBackend("tzdb");
                                                    tqex::SetStorageIoTransport(
                                                        tqex::IoTransportKindToName(
                                                            tz->transport_kind()));
                                                    tqex::SetStorageColLayout(
                                                        tqex_gpu_store::COL_VARCHAR_FLAT);
                                                    emit_len_avg_rows(res_rows, res_n,
                                                                      "tzdb_len_u16_cold");
                                                    return true;
                                                }
                                            }
                                        }
                                    } else if (can_i32) {
                                        std::vector<int32_t> row_len32(
                                            static_cast<size_t>(total_rows), 0);
                                        std::atomic<bool> i32_ovf(false);
                                        std::atomic<size_t> next_rg(0u);
                                        auto fill_i32 = [&]() {
                                            for (;;) {
                                                const size_t i = next_rg.fetch_add(
                                                    1u, std::memory_order_relaxed);
                                                if (i >= rg_lencodes.size()) break;
                                                const TzdbVarcharRgLenCodes &rg = rg_lencodes[i];
                                                const uint64_t rstart = tz->row_start(rg.rg_idx);
                                                const uint32_t rc = rg.row_count;
                                                int32_t *dst = row_len32.data() + rstart;
                                                const uint32_t *dl = rg.dict_lens.data();
                                                const uint32_t *cd = rg.codes.data();
                                                for (uint32_t r = 0u; r < rc; ++r) {
                                                    const uint32_t c = cd[r];
                                                    if (rg.has_null && c == 0u) {
                                                        dst[r] = 0;
                                                    } else {
                                                        const uint32_t len = dl[c];
                                                        if (len > 0x7FFFFFFFu) {
                                                            i32_ovf.store(
                                                                true, std::memory_order_relaxed);
                                                            return;
                                                        }
                                                        dst[r] = static_cast<int32_t>(len);
                                                    }
                                                }
                                            }
                                        };
                                        if (nw <= 1u) {
                                            fill_i32();
                                        } else {
                                            std::vector<std::thread> ths;
                                            ths.reserve(nw - 1u);
                                            for (size_t w = 1u; w < nw; ++w) {
                                                ths.emplace_back(fill_i32);
                                            }
                                            fill_i32();
                                            for (size_t i = 0u; i < ths.size(); ++i) ths[i].join();
                                        }
                                        if (!i32_ovf.load(std::memory_order_acquire)) {
                                            const tqex_gpu_store::ColKey lkey{th, total_rows,
                                                                              len_i32_cidx, 0u};
                                            if (store->upload_fixed(lkey, row_len32.data(), 4,
                                                                    nullptr, total_rows, 0) == 0 &&
                                                run_sparse_key_len_i32()) {
                                                return true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                std::vector<GpuFixedCompColSpec> fixed_cols;
                fixed_cols.push_back(GpuFixedCompColSpec(key_si, key_type));
                std::vector<StorageIndex> str_cols;
                str_cols.push_back(str_si);
                if (EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_cols, str_cols,
                                              store)) {
                    p.aggregate_backend.Wait();
                    if (!store) store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
                    if (store && (store->res_fixed_len_avg_topn_v2 != nullptr ||
                                  (byte_length && store->res_fixed_len_avg_topn != nullptr))) {
                    std::vector<tqex_gpu_store::FixedLenAvgRow> res_rows(win);
                    unsigned res_n = 0;
                    const int res_rc =
                        store->res_fixed_len_avg_topn_v2
                            ? store->res_fixed_len_avg_topn_v2(
                                  th, total_rows, key_cidx, str_cidx, byte_length ? 1 : 0,
                                  /*filter_nonempty=*/1, shape.spec.min_activity_count,
                                  shape.spec.descending ? 1 : 0, win, res_rows.data(), &res_n)
                            : store->res_fixed_len_avg_topn(
                                  th, total_rows, key_cidx, str_cidx,
                                  /*filter_nonempty=*/1, shape.spec.min_activity_count,
                                  shape.spec.descending ? 1 : 0, win, res_rows.data(), &res_n);
                    if (res_rc == 0) {
                        emit_len_avg_rows(res_rows, res_n, "full_varchar");
                        return true;
                    }
                    }
                }
            }
        }
    }
#endif
    if (state.resident_cache_build || !state.CanReadRawVarchar(p)) {
        return false;
    }
    const auto *api = p.aggregate_backend.Metadata()->LengthAvgAPI(byte_length);
    if (!api)
        return false;
    p.aggregate_backend.Wait();
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    auto global = runtime.global_state.get();
    auto seed = runtime.local_state.get();
    if (!global || !seed)
        return false;
    unsigned wcount =
        std::min<idx_t>({8, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
                         std::max<idx_t>(1, global->MaxThreads())});
    auto limit = std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes());
    if (limit < (128ULL << 20))
        return false;
    std::unique_ptr<void, decltype(api->destroy)> session(api->create(1u << 20, wcount),
                                                          api->destroy);
    if (!session)
        return false;
    std::atomic<bool> retry{false};
    std::vector<std::exception_ptr> errors(wcount);
#ifdef TQEX_PACKED_VARCHAR_130
    DuckTableEntry *packed_dt = nullptr;
    ParallelTableScanState packed_parallel;
    StorageIndex packed_key_si, packed_str_si;
    if (byte_length && bind.table.IsDuckTable() &&
        !scan.column_ids[shape.spec.key_slot].IsVirtualColumn() &&
        !scan.column_ids[shape.spec.value_slot].IsVirtualColumn()) {
        auto &dt = bind.table.Cast<DuckTableEntry>();
        if (TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
            packed_dt = &dt;
            packed_key_si =
                ResolveLateFetchStorageIndex(dt, scan.column_ids[shape.spec.key_slot]);
            packed_str_si =
                ResolveLateFetchStorageIndex(dt, scan.column_ids[shape.spec.value_slot]);
            dt.GetStorage().InitializeParallelScan(ctx.client, packed_parallel);
        }
    }
#endif
    auto run = [&](unsigned w) {
        try {
            std::unique_ptr<FLEntry[]> rows(new FLEntry[FLRows]);
            std::unique_ptr<uint8_t[]> bytes;
            if (!byte_length)
                bytes.reset(new uint8_t[FLBytes]);
            unsigned nr = 0, nb = 0;
            auto flush = [&]() {
                if (nr && api->push(session.get(), w, rows.get(), nr, bytes.get(), nb))
                    throw ExecutorException("fused length push failed");
                nr = nb = 0;
            };
#ifdef TQEX_PACKED_VARCHAR_130
            if (packed_dt) {
                auto &tx = DuckTransaction::Get(ctx.client, packed_dt->catalog);
                TableScanState full_st;
                full_st.Initialize({packed_key_si, packed_str_si}, ctx.client, nullptr);
                TableScanState key_only_st;
                key_only_st.Initialize({packed_key_si}, ctx.client, nullptr);
                DataChunk key_chunk, fallback_chunk;
                key_chunk.Initialize(ctx.client, {key_type});
                fallback_chunk.Initialize(ctx.client, {key_type, LogicalType::VARCHAR});
                std::vector<uint32_t> unpack_buf(STANDARD_VECTOR_SIZE + 64u);
                std::vector<uint32_t> fsst_lens;

                auto read_key_val = [&](const UnifiedVectorFormat &kf, idx_t j) -> int64_t {
                    switch (key_type.id()) {
                    case LogicalTypeId::TINYINT:
                        return reinterpret_cast<const int8_t *>(kf.data)[j];
                    case LogicalTypeId::SMALLINT:
                        return reinterpret_cast<const int16_t *>(kf.data)[j];
                    case LogicalTypeId::INTEGER:
                        return reinterpret_cast<const int32_t *>(kf.data)[j];
                    default:
                        return reinterpret_cast<const int64_t *>(kf.data)[j];
                    }
                };

                while (!retry.load(std::memory_order_relaxed)) {
                    if (!packed_dt->GetStorage().NextParallelScan(ctx.client, packed_parallel,
                                                                  full_st))
                        break;
                    auto &ts = full_st.table_state;
                    RowGroup *group = ts.row_group;
                    if (!group)
                        continue;
                    bool fast_rg = (group->GetCommittedRowCount() == group->count);
                    auto &str_cs = ts.column_scans[1];
                    if (fast_rg && !str_cs.current)
                        fast_rg = false;
                    if (fast_rg) {
                        for (auto *s = str_cs.current; s;
                             s = str_cs.segment_tree->GetNextSegment(s)) {
                            const auto ct = s->GetCompressionFunction().type;
                            if (!s->block || s->segment_type != ColumnSegmentType::PERSISTENT ||
                                (ct != CompressionType::COMPRESSION_DICTIONARY &&
                                 ct != CompressionType::COMPRESSION_FSST)) {
                                fast_rg = false;
                                break;
                            }
                        }
                    }
                    if (!fast_rg) {
                        for (;;) {
                            fallback_chunk.Reset();
                            group->Scan(tx, ts, fallback_chunk);
                            const idx_t n = fallback_chunk.size();
                            if (!n)
                                break;
                            UnifiedVectorFormat a, b;
                            fallback_chunk.data[0].ToUnifiedFormat(n, a);
                            fallback_chunk.data[1].ToUnifiedFormat(n, b);
                            const auto *ss = UnifiedVectorFormat::GetData<string_t>(b);
                            for (idx_t i = 0; i < n; ++i) {
                                const auto k = b.sel->get_index(i);
                                if (!b.validity.RowIsValid(k))
                                    continue;
                                const unsigned m = static_cast<unsigned>(ss[k].GetSize());
                                if (m == 0u)
                                    continue;
                                if (m > 0x7fffffffu) {
                                    retry.store(true);
                                    return;
                                }
                                if (nr == FLRows)
                                    flush();
                                const auto j = a.sel->get_index(i);
                                const bool kv = a.validity.RowIsValid(j);
                                rows[nr++] = {kv ? read_key_val(a, j) : 0LL,
                                              m | (kv ? 0u : 0x80000000u), 0u};
                            }
                        }
                        continue;
                    }

                    // Fast persistent path: scan ONLY key_col into 2048-row chunks while reading
                    // exact byte lengths directly from COMPRESSION_DICTIONARY / COMPRESSION_FSST.
                    auto &ks = key_only_st.table_state;
                    ks.max_row = ts.max_row;
                    if (!ks.column_scans)
                        ks.Initialize(group->GetCollection().GetTypes());
                    if (!group->InitializeScanWithOffset(ks, ts.vector_index)) {
                        retry.store(true);
                        return;
                    }
                    ColumnSegment *sseg = str_cs.current;
                    ColumnSegment *pinned_seg = nullptr;
                    bool is_dict = false;
                    PackedDictBlockView dv;
                    PackedFsstBlockView fv;
                    uint32_t fsst_running_end = 0;
                    idx_t fsst_consumed = 0;
                    idx_t vec_row0 = group->start + ts.vector_index * STANDARD_VECTOR_SIZE;

                    for (;;) {
                        key_chunk.Reset();
                        group->Scan(tx, ks, key_chunk);
                        const idx_t n = key_chunk.size();
                        if (!n)
                            break;
                        UnifiedVectorFormat kf;
                        key_chunk.data[0].ToUnifiedFormat(n, kf);
                        const bool k_all_valid = kf.validity.AllValid();
                        const bool k_const =
                            (key_chunk.data[0].GetVectorType() == VectorType::CONSTANT_VECTOR);
                        const int64_t k_const_val =
                            (k_const && k_all_valid) ? read_key_val(kf, 0) : 0LL;
                        const bool k_const_valid = k_const ? kf.validity.RowIsValid(0) : true;

                        idx_t pos = 0;
                        while (pos < n) {
                            const idx_t abs_r = vec_row0 + pos;
                            while (sseg && abs_r >= sseg->start + sseg->count) {
                                sseg = str_cs.segment_tree->GetNextSegment(sseg);
                            }
                            if (!sseg || abs_r < sseg->start) {
                                retry.store(true);
                                return;
                            }
                            if (sseg != pinned_seg) {
                                is_dict = (sseg->GetCompressionFunction().type ==
                                           CompressionType::COMPRESSION_DICTIONARY);
                                if (is_dict) {
                                    if (!dv.Pin(sseg)) {
                                        retry.store(true);
                                        return;
                                    }
                                } else {
                                    if (!fv.Pin(sseg)) {
                                        retry.store(true);
                                        return;
                                    }
                                    const idx_t aligned =
                                        BitpackingPrimitives::RoundUpToAlgorithmGroupSize(
                                            fv.seg_count);
                                    if (fsst_lens.size() < aligned)
                                        fsst_lens.resize(aligned);
                                    if (fv.width == 0u) {
                                        std::memset(fsst_lens.data(), 0,
                                                    fv.seg_count * sizeof(uint32_t));
                                    } else {
                                        BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                            data_ptr_cast(fsst_lens.data()),
                                            const_cast<data_ptr_t>(fv.packed_lens), aligned,
                                            fv.width);
                                    }
                                    fsst_running_end = 0;
                                    fsst_consumed = 0;
                                }
                                pinned_seg = sseg;
                            }
                            const idx_t rel = abs_r - sseg->start;
                            const idx_t take = std::min<idx_t>(n - pos, sseg->count - rel);
                            if (is_dict) {
                                if (dv.width > 0u) {
                                    constexpr idx_t align =
                                        BitpackingPrimitives::BITPACKING_ALGORITHM_GROUP_SIZE;
                                    const idx_t skip = rel % align;
                                    const idx_t read =
                                        BitpackingPrimitives::RoundUpToAlgorithmGroupSize(skip +
                                                                                          take);
                                    BitpackingPrimitives::UnPackBuffer<uint32_t>(
                                        data_ptr_cast(unpack_buf.data()),
                                        const_cast<data_ptr_t>(dv.packed_codes +
                                                               ((rel - skip) * dv.width) / 8u),
                                        read, dv.width);
                                    if (k_const && k_const_valid) {
                                        for (idx_t i = 0; i < take; ++i) {
                                            const uint32_t code = unpack_buf[skip + i];
                                            if (code == 0u || code == dv.empty_code)
                                                continue;
                                            if (code >= dv.entries) {
                                                retry.store(true);
                                                return;
                                            }
                                            const uint32_t m =
                                                dv.idx_buf[code] - dv.idx_buf[code - 1u];
                                            if (nr == FLRows)
                                                flush();
                                            rows[nr++] = {k_const_val, m, 0u};
                                        }
                                    } else {
                                        for (idx_t i = 0; i < take; ++i) {
                                            const uint32_t code = unpack_buf[skip + i];
                                            if (code == 0u || code == dv.empty_code)
                                                continue;
                                            if (code >= dv.entries) {
                                                retry.store(true);
                                                return;
                                            }
                                            const uint32_t m =
                                                dv.idx_buf[code] - dv.idx_buf[code - 1u];
                                            const auto j = kf.sel->get_index(pos + i);
                                            const bool kv =
                                                k_all_valid || kf.validity.RowIsValid(j);
                                            if (nr == FLRows)
                                                flush();
                                            rows[nr++] = {kv ? read_key_val(kf, j) : 0LL,
                                                          m | (kv ? 0u : 0x80000000u), 0u};
                                        }
                                    }
                                }
                            } else if (fv.has_symtable && fv.dict_size > 0u) {
                                while (fsst_consumed < rel) {
                                    fsst_running_end += fsst_lens[fsst_consumed++];
                                }
                                const uint8_t *slen = fv.sym_len;
                                for (idx_t i = 0; i < take; ++i) {
                                    const uint32_t cl = fsst_lens[rel + i];
                                    fsst_running_end += cl;
                                    ++fsst_consumed;
                                    if (cl == 0u)
                                        continue;
                                    if (fsst_running_end > fv.dict_size) {
                                        retry.store(true);
                                        return;
                                    }
                                    const uint8_t *cp =
                                        fv.payload_start + (fv.dict_size - fsst_running_end);
                                    uint32_t m = 0u;
                                    for (uint32_t p_i = 0u; p_i < cl;) {
                                        const uint8_t c = cp[p_i];
                                        if (c == 255u) {
                                            if (p_i + 1u < cl)
                                                m += 1u;
                                            p_i += 2u;
                                        } else {
                                            m += slen[c];
                                            p_i += 1u;
                                        }
                                    }
                                    if (m == 0u)
                                        continue;
                                    if (nr == FLRows)
                                        flush();
                                    if (k_const && k_const_valid) {
                                        rows[nr++] = {k_const_val, m, 0u};
                                    } else {
                                        const auto j = kf.sel->get_index(pos + i);
                                        const bool kv = k_all_valid || kf.validity.RowIsValid(j);
                                        rows[nr++] = {kv ? read_key_val(kf, j) : 0LL,
                                                      m | (kv ? 0u : 0x80000000u), 0u};
                                    }
                                }
                            }
                            pos += take;
                        }
                        vec_row0 += n;
                    }
                }
                if (!retry.load(std::memory_order_relaxed))
                    flush();
                return;
            }
#endif
            unique_ptr<LocalTableFunctionState> local;
            if (w) {
                TableFunctionInitInput ti(scan.bind_data.get(), scan.column_ids,
                                          scan.projection_ids, scan.table_filters.get());
                local = scan.function.init_local(ctx, ti, global);
            }
            TableFunctionInput in(scan.bind_data.get(), w ? local.get() : seed, global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            while (!retry.load()) {
                chunk.Reset();
                scan.function.function(ctx.client, in, chunk);
                const auto n = chunk.size();
                if (!n)
                    break;
                UnifiedVectorFormat a, b;
                chunk.data[shape.spec.key_slot].ToUnifiedFormat(n, a);
                chunk.data[shape.spec.value_slot].ToUnifiedFormat(n, b);
                auto ss = reinterpret_cast<const string_t *>(b.data);
                auto read_key = [&](idx_t j) -> int64_t {
                    switch (key_type.id()) {
                    case LogicalTypeId::TINYINT:
                        return reinterpret_cast<const int8_t *>(a.data)[j];
                    case LogicalTypeId::SMALLINT:
                        return reinterpret_cast<const int16_t *>(a.data)[j];
                    case LogicalTypeId::INTEGER:
                        return reinterpret_cast<const int32_t *>(a.data)[j];
                    default:
                        return reinterpret_cast<const int64_t *>(a.data)[j];
                    }
                };
                if (byte_length && a.validity.AllValid() && b.validity.AllValid() &&
                    !a.sel->IsSet() && !b.sel->IsSet() && key_type == LogicalType::BIGINT) {
                    const auto *ks64 = reinterpret_cast<const int64_t *>(a.data);
                    for (idx_t i = 0; i < n; ++i) {
                        const unsigned m = ss[i].GetSize();
                        if (m > 0x7fffffffu) {
                            retry.store(true);
                            return;
                        }
                        if (nr == FLRows)
                            flush();
                        rows[nr++] = {ks64[i], m, 0u};
                    }
                } else {
                    for (idx_t i = 0; i < n; ++i) {
                        auto j = a.sel->get_index(i), k = b.sel->get_index(i);
                        unsigned m = b.validity.RowIsValid(k) ? ss[k].GetSize() : 0;
                        if (m > (byte_length ? 0x7fffffffu : FLBytes)) {
                            retry.store(true);
                            return;
                        }
                        if (nr == FLRows || (!byte_length && nb + m > FLBytes))
                            flush();
                        if (!byte_length && m) {
                            std::memcpy(bytes.get() + nb, ss[k].GetData(), m);
                            nb += m;
                        }
                        const auto length_or_end = byte_length ? m : nb;
                        const bool valid = a.validity.RowIsValid(j);
                        rows[nr++] = {valid ? read_key(j) : 0LL,
                                      length_or_end | (valid ? 0u : 0x80000000u), 0u};
                    }
                }
            }
            if (!retry.load())
                flush();
        } catch (...) {
            errors[w] = std::current_exception();
            retry.store(true);
        }
    };
    std::vector<std::thread> threads;
    try {
        for (unsigned w = 1; w < wcount; ++w)
            threads.emplace_back(run, w);
        run(0);
    } catch (...) {
        retry.store(true);
        for (auto &t : threads)
            t.join();
        throw;
    }
    for (auto &t : threads)
        t.join();
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
    if (retry.load())
        return false;
    FLRow winners[FLWindow];
    unsigned n = 0;
    auto rc = api->finish(session.get(), shape.spec.min_activity_count, shape.spec.descending,
                          winners, &n);
    if (rc == 1)
        return false;
    if (rc)
        throw ExecutorException("fused length finish failed");
    const auto begin = std::min<unsigned>(p.grouped_offset, n),
               end = std::min<unsigned>(begin + p.grouped_limit, n);
    out.SetCardinality(end - begin);
    for (unsigned i = begin; i < end; ++i) {
        auto r = winners[i];
        for (idx_t c = 0; c < p.types.size(); ++c) {
            auto src = p.grouped_output_sources[c];
            out.SetValue(c, i - begin,
                         src == 0 ? ((r.occupied & 2u) ? Value(key_type)
                                                       : GroupedKeyValue(key_type, r.key))
                         : src == 1 + shape.avg_aggregate_index
                             ? Value::DOUBLE(double(r.sum) / double(r.count))
                             : Value::BIGINT(r.count));
        }
    }
    if (std::getenv("TQEX_LENGTH_AVG_TRACE"))
        std::fprintf(stderr, "TQEX_LENGTH_AVG complete candidates=%u mode=%s\n", n,
                     byte_length ? "bytes" : "utf8");
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "streaming_length_avg");
    }
    return true;
}

} // namespace tqex
} // namespace duckdb
