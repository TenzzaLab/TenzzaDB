// SPDX-License-Identifier: Apache-2.0
// Selective parallel filtered scan executor using ExecFlushSparseScanChunks (strict -std=c++11).
#include "runtime/legacy_scans/legacy_scan_decl.hpp"

#include "duckdb/execution/partition_info.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <thread>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

// Thin adapter bridging TrySparseParallelScan to ExecFlushSparseScanChunks.
class NativeScanMorsel {
public:
    NativeScanMorsel(const NativePlan &plan_p, TqexExecutionSourceStateShared & /*state_p*/)
        : plan_(plan_p) {}
    void Append(DataChunk &chunk) { chunks_.push_back(&chunk); }
    void Flush(TqexExecutionSourceStateShared &state) {
        ExecFlushSparseScanChunks(plan_, state, chunks_);
    }

private:
    const NativePlan &plan_;
    vector<DataChunk *> chunks_;
};

} // namespace

bool TrySparseParallelScan(ExecutionContext &ctx, const NativePlan &plan,
                                  TqexExecutionSourceStateShared &state) {
    if (!plan.scan || !ScanFiltersPushed(plan) || state.resident_cache_hit || state.resident_cache_build ||
        !plan.varchar_dictionary_requests.empty() || plan.filter_program || !plan.filter_clauses.empty() ||
        !plan.string_filters.empty() || !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0)
        return false;
    const auto &scan = *plan.scan;
    if (scan.function.name != "seq_scan" || !scan.bind_data || !scan.function.get_partition_data ||
        !scan.function.init_local || !scan.projection_ids.empty() || scan.output_types.size() > 4 ||
        !state.scan_global_state || scan.table_filters->filters.size() != 1)
        return false;
    for (const auto &type : scan.output_types) {
        if (type != LogicalType::INTEGER && type != LogicalType::BIGINT)
            return false;
    }
    const auto &entry = *scan.table_filters->filters.begin();
    if (entry.first >= scan.column_ids.size() || scan.column_ids[entry.first].IsRowIdColumn() ||
        entry.second->filter_type != TableFilterType::CONSTANT_COMPARISON ||
        entry.second->Cast<ConstantFilter>().comparison_type != ExpressionType::COMPARE_EQUAL)
        return false;
    auto &table = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly())
        return false;
    auto stats = table.GetStatistics(ctx.client, scan.column_ids[entry.first].GetPrimaryIndex());
    const auto rows = TqexGetTableTotalRows(ctx.client, table);
    if (!stats || !stats->GetDistinctCount() || rows / stats->GetDistinctCount() > 256)
        return false;
    idx_t workers = std::min<idx_t>({8, state.scan_global_state->MaxThreads(),
                                    idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads())});
    // Respect an explicit serial or reduced producer limit.
    if (auto setting = std::getenv("TQEX_NATIVE_SCAN_THREADS")) {
        char *end = nullptr;
        auto requested = std::strtoull(setting, &end, 10);
        if (end != setting && !*end) workers = std::min<idx_t>(workers, requested);
    }
    if (workers < 2) return false;
    // Speculate on a fresh cursor. Do not publish rows until all partitions
    // finish; skewed predicates retry from the untouched original cursor.
    auto rt = CreateNativeScanRuntimeState(ctx, scan);
    if (!rt.global_state || !rt.local_state) return false;
    struct Packet { idx_t partition, worker; unique_ptr<DataChunk> chunk; };
    std::vector<std::vector<Packet>> packets(workers);
    std::vector<std::exception_ptr> errors(workers);
    std::atomic<idx_t> matches{0}, chunks{0};
    std::atomic<bool> stop{false};
    auto run = [&](idx_t w) {
        try {
            TableFunctionInitInput ti(scan.bind_data.get(), scan.column_ids, scan.projection_ids, scan.table_filters.get());
            auto local = w ? scan.function.init_local(ctx, ti, rt.global_state.get()) : std::move(rt.local_state);
            TableFunctionInput in(scan.bind_data.get(), local.get(), rt.global_state.get());
            auto info = OperatorPartitionInfo::BatchIndex();
            TableFunctionGetPartitionInput part(scan.bind_data.get(), local.get(), rt.global_state.get(), info);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            while (!stop.load()) {
                chunk.Reset();
                scan.function.function(ctx.client, in, chunk);
                if (!chunk.size()) break;
                if (matches.fetch_add(chunk.size()) + chunk.size() > STANDARD_VECTOR_SIZE || chunks.fetch_add(1) >= 32) {
                    stop.store(true);
                    break;
                }
                auto copy = make_uniq<DataChunk>();
                copy->Initialize(ctx.client, scan.output_types);
                chunk.Copy(*copy);
                packets[w].push_back({scan.function.get_partition_data(ctx.client, part).batch_index, w, std::move(copy)});
            }
        } catch (...) { errors[w] = std::current_exception(); stop.store(true); }
    };
    std::vector<std::thread> threads;
    try {
        for (idx_t w = 1; w < workers; ++w) threads.emplace_back(run, w);
        run(0);
    } catch (...) {
        stop.store(true);
        for (auto &t : threads) t.join();
        throw;
    }
    for (auto &t : threads) t.join();
    for (auto &e : errors) if (e) std::rethrow_exception(e);
    if (stop.load()) return false;
    std::vector<Packet *> ordered;
    for (auto &worker : packets) for (auto &p : worker) ordered.push_back(&p);
    std::stable_sort(ordered.begin(), ordered.end(), [](Packet *a, Packet *b) { return a->partition < b->partition; });
    for (size_t i = 1; i < ordered.size(); ++i)
        if (ordered[i]->partition == ordered[i-1]->partition && ordered[i]->worker != ordered[i-1]->worker)
            return false;
    NativeScanMorsel morsel(plan, state);
    for (auto *p : ordered) morsel.Append(*p->chunk);
    morsel.Flush(state);
    return true;
}

} // namespace tqex
} // namespace duckdb
