// SPDX-License-Identifier: Apache-2.0
// Resident and streaming GPU numeric grouped count scan executor (strict -std=c++11).
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130
static bool NumericCountExtractPlanNeFilter(const NativePlan &p, int64_t &ne_val_out) {
    if (p.filter_clauses.empty() || p.filter_root_index < 0 ||
        static_cast<idx_t>(p.filter_root_index) >= p.filter_clauses.size()) {
        return false;
    }
    const NativeFilterClauseSpec *cmp_clause = nullptr;
    const NativeFilterClauseSpec &root =
        p.filter_clauses[static_cast<idx_t>(p.filter_root_index)];
    if (root.kind == TQEX_FILTER_CLAUSE_COMPARE) {
        cmp_clause = &root;
    } else if (root.kind == TQEX_FILTER_CLAUSE_AND &&
               root.left_index >= 0 && root.right_index >= 0 &&
               static_cast<idx_t>(root.left_index) < p.filter_clauses.size() &&
               static_cast<idx_t>(root.right_index) < p.filter_clauses.size()) {
        const NativeFilterClauseSpec &lhs =
            p.filter_clauses[static_cast<idx_t>(root.left_index)];
        const NativeFilterClauseSpec &rhs =
            p.filter_clauses[static_cast<idx_t>(root.right_index)];
        if (lhs.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL &&
            rhs.kind == TQEX_FILTER_CLAUSE_COMPARE &&
            lhs.column_index == rhs.column_index) {
            cmp_clause = &rhs;
        } else if (rhs.kind == TQEX_FILTER_CLAUSE_IS_NOT_NULL &&
                   lhs.kind == TQEX_FILTER_CLAUSE_COMPARE &&
                   lhs.column_index == rhs.column_index) {
            cmp_clause = &lhs;
        }
    }
    if (!cmp_clause || cmp_clause->compare_kind != TQEX_FILTER_COMPARE_NE ||
        cmp_clause->column_index < 0 ||
        static_cast<idx_t>(cmp_clause->column_index) >= p.filter_input_indices.size() ||
        p.filter_input_indices[static_cast<idx_t>(cmp_clause->column_index)] != 0) {
        return false;
    }
    return TqexExtractIntConstant(cmp_clause->scalar_value, ne_val_out);
}
#endif

bool TryNumericStream(ExecutionContext &ctx, const NativePlan &p, TqexExecutionSourceStateShared &state,
                      DataChunk &out) {
    using namespace tqex_numeric_count;
    const bool small = p.scan && p.scan->output_types.size() == 1 &&
                       p.scan->output_types[0] == LogicalType::SMALLINT;
    const bool integer = p.scan && p.scan->output_types.size() == 1 &&
                         p.scan->output_types[0] == LogicalType::INTEGER;
    const auto count_source = GroupedAggregateSourceOffset(p);
    const bool full = p.grouped_limit == -1 && p.grouped_offset == 0;
    constexpr unsigned full_window = 1024;
    const bool unordered_full =
        full && p.grouped_order_sources.empty() && p.grouped_order_descending.empty();
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 || !p.scan ||
        !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        p.scan->output_types.size() != 1 ||
        (!small && !integer && p.scan->output_types[0] != LogicalType::BIGINT) ||
        p.scan->column_ids.size() != 1 || p.scan->column_ids[0].IsRowIdColumn() ||
        !p.scan->projection_ids.empty() || p.grouped_group_key_input_index != 0 ||
        (small && (p.types.size() != 2 || p.types[0] != LogicalType::SMALLINT ||
                   p.types[1] != LogicalType::BIGINT ||
                   p.grouped_group_key_type != LogicalType::SMALLINT)) ||
        p.grouped_keys.size() > 1 ||
        !p.grouped_literal_outputs.empty() ||
        (!p.grouped_keys.empty() && (p.grouped_keys[0].runtime_source_index != 0 ||
                                     p.grouped_keys[0].logical_type != p.scan->output_types[0])) ||
        p.grouped_aggregates.size() != 1 ||
        p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        (!unordered_full &&
         (p.grouped_order_sources != vector<idx_t>{count_source} || p.grouped_order_descending.size() != 1 ||
          !p.grouped_order_descending[0])) ||
        p.grouped_having_count_greater_than >= 0 || p.grouped_filtered_topn ||
        p.fused_expression_program || !p.string_filters.empty() ||
        !p.expression_instructions.empty() || (!full && p.grouped_limit < 1) ||
        p.grouped_limit > 1024 || p.grouped_offset < 0 || p.grouped_offset > 1024 ||
        state.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.varchar_dictionary_requests.empty())
        return false;
    if (std::any_of(p.grouped_output_sources.begin(), p.grouped_output_sources.end(),
                    [count_source](idx_t source) { return source > count_source; }) ||
        std::any_of(p.grouped_affine_outputs.begin(), p.grouped_affine_outputs.end(),
                    [&](const NativeGroupedAffineOutputSpec &output) {
                        return output.base_key_index != 0 || output.result_type != p.scan->output_types[0];
                    }))
        return false;
    auto &scan = *p.scan;
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable())
        return false;
    auto bound = TqexGetTableTotalRows(ctx.client, bind.table);
    if (bound > MaxRows)
        return false;
    const bool has_plan_filter =
        !p.filter_clauses.empty() || p.filter_program || p.filter_root_index >= 0;
#ifdef TQEX_PACKED_VARCHAR_130
    if (bound > 0 && !scan.column_ids[0].IsVirtualColumn()) {
        int32_t has_ne = 0;
        int64_t ne_val = 0;
        bool filters_ok = !ScanFiltersPushed(p) && !has_plan_filter;
        if (!filters_ok && ScanFiltersPushed(p) && !has_plan_filter &&
            scan.table_filters->filters.size() == 1) {
            const auto &tf_entry = *scan.table_filters->filters.begin();
            int32_t pred_op = -1;
            if (tf_entry.first == 0 && TqexExtractSingleIntFilter(*tf_entry.second, pred_op, ne_val) &&
                pred_op == tqex_tcr_fused::PRED_NE) {
                has_ne = 1;
                filters_ok = true;
            }
        } else if (!filters_ok && !ScanFiltersPushed(p) && has_plan_filter &&
                   NumericCountExtractPlanNeFilter(p, ne_val)) {
            has_ne = 1;
            filters_ok = true;
        }
        if (filters_ok) {
            auto &dt = bind.table.Cast<DuckTableEntry>();
            const auto *store = NativeAggregateBackend::IsFastScanReadyNow()
                                    ? p.aggregate_backend.Metadata()->GpuColumnStoreAPI()
                                    : nullptr;
            if ((!store || store->res_fixed_count_topn) && TqexGpuStoreEnabled() &&
                TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
                const StorageIndex col_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[0]);
                const uint64_t th = TqexGpuTableHash(dt);
                if (EnsureGpuFixedCompColumn(ctx.client, dt, th, bound, col_si,
                                             scan.output_types[0], store)) {
                    p.aggregate_backend.Wait();
                    if (!store) store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
                    if (store && store->res_fixed_count_topn) {
                    const unsigned req_win = full ? (full_window + 1u)
                                                  : static_cast<unsigned>(p.grouped_limit + p.grouped_offset);
                    std::vector<tqex_gpu_store::FixedCountRow> res_rows(req_win);
                    unsigned res_n = 0;
                    const int res_rc = store->res_fixed_count_topn(
                        th, bound, static_cast<uint32_t>(col_si.GetPrimaryIndex()),
                        has_ne, ne_val, req_win, res_rows.data(), &res_n);
                    if (res_rc == 0 && !(full && res_n > full_window)) {
                        const unsigned start = std::min<unsigned>(res_n, static_cast<unsigned>(p.grouped_offset));
                        out.SetCardinality(res_n - start);
                        const auto &kt = scan.output_types[0];
                        for (unsigned i = start; i < res_n; ++i) {
                            const auto &wrow = res_rows[i];
                            for (idx_t column = 0; column < p.grouped_output_sources.size(); ++column) {
                                const auto source = p.grouped_output_sources[column];
                                Value value;
                                if (source == count_source) {
                                    value = Value::BIGINT(static_cast<int64_t>(wrow.count));
                                } else if (wrow.is_null) {
                                    value = Value(kt);
                                } else if (source == 0) {
                                    value = GroupedKeyValue(kt, wrow.key);
                                } else {
                                    value = GroupedKeyValue(kt,
                                        CheckedGroupedAffineInteger(p.grouped_affine_outputs[source - 1], wrow.key));
                                }
                                out.SetValue(column, i - start, std::move(value));
                            }
                        }
                        if (std::getenv("TQEX_NUMERIC_COUNT_TRACE")) {
                            std::fprintf(stderr, "TQEX_RES_FIXED_COUNT rows=%u has_ne=%d\n", res_n - start, has_ne);
                        }
                        if (state.hook_state_ref) {
                            state.hook_state_ref->RecordExecutionPath("fused", "grouped_fixed_count_topn");
                        }
                        return true;
                    }
                    }
                }
            }
        }
    }
#endif
    if (state.resident_cache_build || has_plan_filter) {
        return false;
    }
    if (std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes()) < (1ull << 30))
        return false;
    const auto *api = p.aggregate_backend.Metadata()->NumericCountAPI();
    if (!api)
        return false;
    p.aggregate_backend.Wait();
    // Keep the original cursor untouched in case the hash or ranking bound is exceeded.
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    auto global = runtime.global_state.get();
    auto seed = runtime.local_state.get();
    if (!global || !seed)
        return false;
    unsigned workers =
        std::min<idx_t>({8, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
                         std::max<idx_t>(1, global->MaxThreads())});
    unsigned slots = 1024;
    while (slots < bound && slots < (small ? (1u << 17) : (1u << 25)))
        slots *= 2;
    std::unique_ptr<void, decltype(api->destroy)> session(
        api->create(slots, workers, unsigned(bound)), api->destroy);
    if (!session)
        return false;
    std::vector<std::exception_ptr> errs(workers);
    struct Tail {
        std::unique_ptr<int64_t[]> keys;
        std::unique_ptr<uint8_t[]> valid;
        unsigned n = 0;
    };
    std::vector<Tail> tails(small && workers > 1 ? workers : 0);
    std::atomic<bool> stop{false};
    auto run = [&](unsigned w) {
        try {
            unique_ptr<LocalTableFunctionState> local;
            if (w) {
                TableFunctionInitInput ti(scan.bind_data.get(), scan.column_ids,
                                          scan.projection_ids, scan.table_filters.get());
                local = scan.function.init_local(ctx, ti, global);
            }
            TableFunctionInput in(scan.bind_data.get(), w ? local.get() : seed, global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            std::unique_ptr<int64_t[]> keys(new int64_t[NCRows]);
            std::unique_ptr<uint8_t[]> valid(new uint8_t[NCRows]);
            unsigned n = 0;
            bool nulls = false;
            bool submitted = false;
            auto flush = [&]() {
                if (n) {
                    submitted = true;
                    int rc =
                        api->push(session.get(), w, keys.get(), nulls ? valid.get() : nullptr, n);
                    if (rc == 1)
                        stop.store(true);
                    else if (rc)
                        throw ExecutorException("numeric count GPU update failed");
                }
                n = 0;
                nulls = false;
            };
            while (!stop.load()) {
                chunk.Reset();
                scan.function.function(ctx.client, in, chunk);
                auto rows = chunk.size();
                if (!rows)
                    break;
                if (n + rows > NCRows)
                    flush();
                UnifiedVectorFormat a;
                chunk.data[0].ToUnifiedFormat(rows, a);
                auto ks = reinterpret_cast<const int64_t *>(a.data);
                bool all = a.validity.AllValid();
                if (!all && !nulls) {
                    std::memset(valid.get(), 1, n);
                    nulls = true;
                }
                if (!small && !integer && all && !a.sel->IsSet()) {
                    std::memcpy(keys.get() + n, ks, rows * 8);
                    if (nulls)
                        std::memset(valid.get() + n, 1, rows);
                } else
                    for (idx_t i = 0; i < rows; ++i) {
                        auto j = a.sel->get_index(i);
                        bool v = all || a.validity.RowIsValid(j);
                        keys[n + i] =
                            v ? (small ? reinterpret_cast<const int16_t *>(a.data)[j]
                                       : integer ? reinterpret_cast<const int32_t *>(a.data)[j]
                                                 : ks[j]) : 0;
                        if (nulls)
                            valid[n + i] = v;
                    }
                n += rows;
            }
            // Sparse producers can hand off their only packet without copying it or
            // initializing a HIP submission stream on every scan thread.
            if (!tails.empty() && !submitted && n && !stop.load()) {
                auto &tail = tails[w];
                tail.keys = std::move(keys);
                if (nulls)
                    tail.valid = std::move(valid);
                tail.n = n;
            } else if (!stop.load())
                flush();
        } catch (...) {
            errs[w] = std::current_exception();
            stop.store(true);
        }
    };
    std::vector<std::thread> threads;
    try {
        for (unsigned w = 1; w < workers; ++w)
            threads.emplace_back(run, w);
        run(0);
    } catch (...) {
        stop.store(true);
        for (auto &t : threads)
            t.join();
        throw;
    }
    for (auto &t : threads)
        t.join();
    for (auto &e : errs)
        if (e)
            std::rethrow_exception(e);
    if (stop.load())
        return false;
    for (unsigned w = 0; w < tails.size(); ++w) {
        const auto &tail = tails[w];
        if (!tail.n)
            continue;
        int rc = api->push(session.get(), w, tail.keys.get(), tail.valid.get(), tail.n);
        if (rc == 1)
            return false;
        if (rc)
            throw ExecutorException("numeric count GPU update failed");
    }
    NCRow winners[NCWindow];
    unsigned n = 0;
    // Ask for one extra group so an unbounded SQL result is never truncated.
    int rc = api->finish(session.get(), full ? full_window + 1 : p.grouped_limit + p.grouped_offset,
                         winners, &n);
    if (std::getenv("TQEX_NUMERIC_COUNT_TRACE"))
        std::fprintf(stderr, "TQEX_NUMERIC_COUNT finish rc=%d rows=%u\n", rc, n);
    if (rc == 1)
        return false;
    if (rc)
        throw ExecutorException("numeric count GPU ranking failed");
    if (full && n > full_window)
        return false;
    unsigned start = std::min<unsigned>(n, p.grouped_offset);
    out.SetCardinality(n - start);
    for (unsigned i = start; i < n; ++i) {
        const auto &winner = winners[i];
        const auto &key_type = scan.output_types[0];
        for (idx_t column = 0; column < p.grouped_output_sources.size(); ++column) {
            const auto source = p.grouped_output_sources[column];
            Value value;
            if (source == count_source) {
                value = Value::BIGINT(winner.count);
            } else if (winner.null_key) {
                value = Value(key_type);
            } else if (source == 0) {
                value = GroupedKeyValue(key_type, winner.key);
            } else {
                value = GroupedKeyValue(key_type,
                    CheckedGroupedAffineInteger(p.grouped_affine_outputs[source - 1], winner.key));
            }
            out.SetValue(column, i - start, std::move(value));
        }
    }
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "streaming_numeric_count");
    }
    return true;
}

} // namespace tqex
} // namespace duckdb
