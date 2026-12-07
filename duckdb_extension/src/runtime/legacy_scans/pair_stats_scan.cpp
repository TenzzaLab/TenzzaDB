// SPDX-License-Identifier: Apache-2.0
// Streaming GPU two-key pair aggregate scan executor (strict -std=c++11).
#include "runtime/legacy_scans/legacy_scan_decl.hpp"

#include "duckdb/main/attached_database.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

struct PairStatsLayout {
    idx_t key0, key1, sum, avg;
    bool wide;
};

static bool GetPairStatsLayout(const NativePlan &p, const TqexExecutionSourceStateShared &s,
                               PairStatsLayout &layout) {
    using namespace tqex_pair_stats;
    if (p.grouped_keys.size() != 2 || p.grouped_aggregates.size() != 3 ||
        !p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        s.resident_cache_hit || s.resident_cache_build ||
        s.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::REQUIRED ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.scan->projection_ids.empty() || !ScanFiltersPushed(p) ||
        p.scan->table_filters->filters.size() != 1 || p.string_filters.size() != 1 ||
        p.filter_program || !p.filter_clauses.empty() || p.string_case ||
        !p.string_transforms.empty() || !p.expression_instructions.empty() ||
        !p.expression_outputs.empty() || p.grouped_filtered_topn || p.grouped_ordered_full ||
        p.grouped_having_count_greater_than >= 0 || GroupedAggregateSourceOffset(p) != 2 ||
        p.grouped_order_sources.size() != 1 || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] || p.grouped_limit < 1 ||
        p.grouped_limit > MaxWindow || p.grouped_offset < 0 ||
        p.grouped_offset > MaxWindow - p.grouped_limit) return false;

    const auto &filter = p.string_filters[0];
    const auto &storage = *p.scan->table_filters->filters.begin();
    if (storage.first != filter.input_index || filter.negate || !filter.literal.empty() ||
        filter.kind != TQEX_STRING_PREDICATE_NE ||
        storage.second->filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = storage.second->Cast<ConstantFilter>();
    if (cmp.comparison_type != ExpressionType::COMPARE_NOTEQUAL || cmp.constant.IsNull() ||
        cmp.constant.type() != LogicalType::VARCHAR || !cmp.constant.GetValue<string>().empty()) return false;

    const auto &types = p.scan->output_types;
    layout.key0 = p.grouped_keys[0].runtime_source_index;
    layout.key1 = p.grouped_keys[1].runtime_source_index;
    if (layout.key0 >= types.size() || layout.key1 >= types.size() ||
        p.grouped_keys[0].logical_type != types[layout.key0] ||
        p.grouped_keys[1].logical_type != LogicalType::INTEGER ||
        types[layout.key1] != LogicalType::INTEGER) return false;
    layout.wide = types[layout.key0] == LogicalType::BIGINT;
    if (!layout.wide && types[layout.key0] != LogicalType::SMALLINT) return false;

    // Preserve the ordinary output projection and accept only the exact three
    // aggregate types implemented by the streaming kernel.
    const auto &count = p.grouped_aggregates[0];
    const auto &sum = p.grouped_aggregates[1];
    const auto &avg = p.grouped_aggregates[2];
    if (p.grouped_order_sources[0] != 2 ||
        count.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        sum.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_SUM ||
        avg.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        count.result_type != LogicalType::BIGINT || sum.result_type != LogicalType::HUGEINT ||
        avg.result_type != LogicalType::DOUBLE) return false;
    layout.sum = sum.runtime_input_index;
    layout.avg = avg.runtime_input_index;
    if (layout.sum >= types.size() || layout.avg >= types.size() ||
        types[layout.sum] != LogicalType::SMALLINT || types[layout.avg] != LogicalType::SMALLINT)
        return false;
    for (auto source : p.grouped_output_sources) {
        if (source >= 5) return false;
    }
    auto &table = p.scan->bind_data->Cast<TableScanBindData>().table;
    return table.IsDuckTable() && table.ParentCatalog().GetAttached().IsReadOnly();
}

template <class T, class Out>
static Out PairStatsValue(const UnifiedVectorFormat &format, idx_t index,
                          uint8_t bit, uint8_t &valid) {
    const auto row = format.sel->get_index(index);
    if (!format.validity.RowIsValid(row)) return 0;
    valid |= bit;
    return UnifiedVectorFormat::GetData<T>(format)[row];
}

} // namespace

bool TryPairStatsScan(ExecutionContext &ctx, const NativePlan &p,
                             TqexExecutionSourceStateShared &state, DataChunk &out) {
    using namespace tqex_pair_stats;
    PairStatsLayout layout;
    if (!GetPairStatsLayout(p, state, layout)) return false;
    const auto *api = p.aggregate_backend.Metadata()->PairStatsAPI();
    if (!api) return false;
    p.aggregate_backend.Wait();
    const auto &scan = *p.scan;
    // Speculate on a separate cursor so a row or device limit can retry with
    // the original execution state, including any DuckDB snapshot filters.
    auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    auto *global = runtime.global_state.get();
    const auto workers = NativeScanParallelThreads(p, global, false);
    if (workers < 2 || workers > 8 || !runtime.local_state) return false;
    std::unique_ptr<void, decltype(api->destroy)> session(api->create(
        std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes())), api->destroy);
    if (!session) return false;

    std::atomic<bool> retry{false};
    vector<std::exception_ptr> errors(workers);
    vector<std::thread> threads;
    auto run = [&](idx_t worker) {
        try {
            TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids,
                                        scan.projection_ids, scan.table_filters.get());
            auto local = worker ? scan.function.init_local(ctx, init, global) : std::move(runtime.local_state);
            if (!local) { retry = true; return; }
            TableFunctionInput args(scan.bind_data.get(), local.get(), global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            std::unique_ptr<Input[]> rows(new Input[BatchRows]);
            unsigned size = 0;
            auto flush = [&]() {
                if (!size) return;
                const auto rc = api->push(session.get(), rows.get(), size);
                if (rc == 1) retry = true;
                else if (rc) throw ExecutorException("ROCm pair aggregate upload failed");
                size = 0;
            };
            while (!retry) {
                chunk.Reset();
                scan.function.function(ctx.client, args, chunk);
                auto n = chunk.size();
                if (!n) break;
                if (size + n > BatchRows) flush();
                if (retry) break;
                UnifiedVectorFormat key0, key1, sum, avg;
                chunk.data[layout.key0].ToUnifiedFormat(n, key0);
                chunk.data[layout.key1].ToUnifiedFormat(n, key1);
                chunk.data[layout.sum].ToUnifiedFormat(n, sum);
                chunk.data[layout.avg].ToUnifiedFormat(n, avg);
                for (idx_t i = 0; i < n; ++i) {
                    uint8_t valid = 0;
                    const auto wide = layout.wide ? PairStatsValue<int64_t, int64_t>(key0, i, 1, valid)
                                                  : PairStatsValue<int16_t, int64_t>(key0, i, 1, valid);
                    const auto narrow = PairStatsValue<int32_t, int32_t>(key1, i, 2, valid);
                    const auto s = PairStatsValue<int16_t, int16_t>(sum, i, 4, valid);
                    const auto a = PairStatsValue<int16_t, int16_t>(avg, i, 8, valid);
                    rows[size++] = {wide, narrow, s, a, valid};
                }
            }
            if (!retry) flush();
        } catch (...) {
            errors[worker] = std::current_exception();
            retry = true;
        }
    };
    try {
        for (idx_t worker = 1; worker < workers; ++worker) threads.emplace_back(run, worker);
        run(0);
    } catch (...) {
        retry = true;
        for (auto &thread : threads) thread.join();
        throw;
    }
    for (auto &thread : threads) thread.join();
    for (auto &error : errors) if (error) std::rethrow_exception(error);
    if (retry) return false;
    Result results[MaxWindow];
    unsigned count = 0;
    const auto rc = api->finish(session.get(), p.grouped_limit + p.grouped_offset, results, &count);
    if (rc == 1) return false;
    if (rc) throw ExecutorException("ROCm pair aggregate export failed");
    const auto offset = std::min<unsigned>(count, p.grouped_offset);
    for (unsigned i = offset; i < count; ++i) {
        const auto &r = results[i];
        Value values[] = {
            !(r.key.valid & 1) ? Value(GroupedKeyType(p, 0)) :
                layout.wide ? Value::BIGINT(r.key.wide_key) : Value::SMALLINT(int16_t(r.key.wide_key)),
            r.key.valid & 2 ? Value::INTEGER(r.key.narrow_key) : Value(LogicalType::INTEGER),
            Value::BIGINT(r.count),
            r.sum_count ? Value::HUGEINT(hugeint_t(r.sum)) : Value(LogicalType::HUGEINT),
            r.avg_count ? Value::DOUBLE(double(r.avg_sum) / r.avg_count) : Value(LogicalType::DOUBLE),
        };
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col)
            out.SetValue(col, i - offset, values[p.grouped_output_sources[col]]);
    }
    out.SetCardinality(count - offset);
    if (std::getenv("TQEX_PAIR_STATS_TRACE")) std::fprintf(stderr, "pair stats rows out=%u\n", count - offset);
    return true;
}

} // namespace tqex
} // namespace duckdb
