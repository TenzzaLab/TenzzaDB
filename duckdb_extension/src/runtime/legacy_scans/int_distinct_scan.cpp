// SPDX-License-Identifier: Apache-2.0
// Resident and streaming GPU grouped integer COUNT(DISTINCT) scan executor (strict -std=c++11).
#include "runtime/legacy_scans/gpu_grouped_distinct_pair_scan_internal.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"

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
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

static bool IsIntDistinctSupportedInt(const LogicalType &t) {
    return t == LogicalType::TINYINT || t == LogicalType::SMALLINT ||
           t == LogicalType::INTEGER || t == LogicalType::BIGINT;
}

static void CopyIntDistinctAsI64(Vector &column, const LogicalType &type, idx_t n, int64_t *dst,
                                 uint8_t *valid, unsigned bit, bool &nulls) {
    UnifiedVectorFormat f;
    column.ToUnifiedFormat(n, f);
    const bool all_valid = f.validity.AllValid();
    if (type == LogicalType::BIGINT && all_valid && !f.sel->IsSet()) {
        std::memcpy(dst, UnifiedVectorFormat::GetData<int64_t>(f), n * sizeof(int64_t));
        return;
    }
    auto read_val = [&](idx_t j) -> int64_t {
        switch (type.id()) {
        case LogicalTypeId::TINYINT:
            return UnifiedVectorFormat::GetData<int8_t>(f)[j];
        case LogicalTypeId::SMALLINT:
            return UnifiedVectorFormat::GetData<int16_t>(f)[j];
        case LogicalTypeId::INTEGER:
            return UnifiedVectorFormat::GetData<int32_t>(f)[j];
        default:
            return UnifiedVectorFormat::GetData<int64_t>(f)[j];
        }
    };
    if (all_valid && !f.sel->IsSet()) {
        for (idx_t i = 0; i < n; ++i) dst[i] = read_val(i);
        return;
    }
    for (idx_t i = 0; i < n; ++i) {
        const auto j = f.sel->get_index(i);
        if (all_valid || f.validity.RowIsValid(j)) {
            dst[i] = read_val(j);
        } else {
            dst[i] = 0;
            valid[i] &= static_cast<uint8_t>(~bit);
            nulls = true;
        }
    }
}

} // namespace

bool TryIntDistinctStream(ExecutionContext &ctx, const NativePlan &p,
                          TqexExecutionSourceStateShared &state, DataChunk &out) {
    using namespace tqex_int_distinct;
    if (!p.scan || !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        state.resident_cache_hit || state.resident_cache_build ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED || GroupedKeyCount(p) != 1 ||
        GroupedAggregateSourceOffset(p) != 1 || p.grouped_filtered_topn ||
        p.grouped_having_count_greater_than >= 0 || p.grouped_order_sources.size() != 1 ||
        p.grouped_order_descending.size() != 1 || !p.grouped_order_descending[0] ||
        p.grouped_ordered_full || p.grouped_unordered_limit || p.grouped_limit < 1 ||
        p.grouped_limit > 64 || p.grouped_offset < 0 || p.grouped_offset > 64 - p.grouped_limit ||
        !p.expression_instructions.empty() || !p.expression_outputs.empty() ||
        !p.filter_clauses.empty() || p.filter_program || p.fused_expression_program ||
        !p.string_filters.empty() || !p.string_transforms.empty() || p.string_case ||
        !p.varchar_dictionary_requests.empty())
        return false;
    auto &scan = *p.scan;
    if (!scan.projection_ids.empty() ||
        (scan.table_filters && !scan.table_filters->filters.empty()) ||
        scan.column_ids.size() != scan.output_types.size())
        return false;
    auto key = p.grouped_keys.empty() ? p.grouped_group_key_input_index
                                      : p.grouped_keys[0].runtime_source_index;
    const auto key_type = GroupedKeyType(p, 0);
    if (key >= scan.output_types.size() || !IsIntDistinctSupportedInt(key_type) ||
        scan.output_types[key] != key_type)
        return false;
    idx_t dis = DConstants::INVALID_INDEX, sum = DConstants::INVALID_INDEX,
          avg = DConstants::INVALID_INDEX;
    LogicalType sum_type, avg_type;
    bool has_count = false;
    auto order = p.grouped_order_sources[0];
    if (!order || order > p.grouped_aggregates.size())
        return false;
    for (auto &a : p.grouped_aggregates) {
        auto slot = a.runtime_input_index;
        auto kind = a.backend_spec.kind;
        if (kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            if (has_count || a.result_type != LogicalType::BIGINT)
                return false;
            has_count = true;
            continue;
        }
        if (slot >= scan.output_types.size() || scan.output_types[slot] != a.input_type)
            return false;
        if (kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
            a.input_type == LogicalType::BIGINT && a.result_type == LogicalType::BIGINT &&
            dis == DConstants::INVALID_INDEX)
            dis = slot;
        else if (kind == TQEX_GROUPED_AGGREGATE_KIND_SUM &&
                 IsIntDistinctSupportedInt(a.input_type) &&
                 a.result_type == LogicalType::HUGEINT && sum == DConstants::INVALID_INDEX) {
            sum = slot;
            sum_type = a.input_type;
        } else if (kind == TQEX_GROUPED_AGGREGATE_KIND_AVG &&
                   IsIntDistinctSupportedInt(a.input_type) &&
                   a.result_type == LogicalType::DOUBLE && avg == DConstants::INVALID_INDEX) {
            avg = slot;
            avg_type = a.input_type;
        } else
            return false;
    }
    auto order_kind = p.grouped_aggregates[order - 1].backend_spec.kind;
    if (dis == DConstants::INVALID_INDEX ||
        (order_kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
         order_kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT))
        return false;
    for (auto s : p.grouped_output_sources)
        if (s > p.grouped_aggregates.size())
            return false;
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable())
        return false;
#ifdef TQEX_PACKED_VARCHAR_130
    if (TryResIntDistinctScan(ctx, p, state, key, key_type, dis, sum, sum_type, avg, avg_type,
                              order_kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR, out))
        return true;
#endif
    auto bound = TqexGetTableTotalRows(ctx.client, bind.table);
    if (bound > (1u << 27))
        return false;
    auto api = p.aggregate_backend.Metadata()->IntDistinctAPI();
    if (!api)
        return false;
    p.aggregate_backend.Wait();
    auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    auto global = runtime.global_state.get();
    auto seed = runtime.local_state.get();
    if (!global || !seed)
        return false;
    unsigned workers =
        std::min<idx_t>({8, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
                         std::max<idx_t>(1, global->MaxThreads())});
    std::unique_ptr<void, decltype(api->destroy)> session(
        api->create(workers, bound,
                    std::min(TqexResidentTotalLiveBytes(), TqexResidentExecutionHeadroomBytes())),
        api->destroy);
    if (!session)
        return false;
    std::atomic<bool> retry{false};
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    auto run = [&](unsigned w) {
        try {
            unique_ptr<LocalTableFunctionState> local;
            if (w) {
                TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids,
                                            scan.projection_ids, scan.table_filters.get());
                local = scan.function.init_local(ctx, init, global);
            }
            TableFunctionInput input(scan.bind_data.get(), w ? local.get() : seed, global);
            DataChunk c;
            c.Initialize(ctx.client, scan.output_types);
            std::vector<int64_t> keys(Batch);
            std::vector<int64_t> vals(Batch);
            std::vector<int64_t> sums(sum != DConstants::INVALID_INDEX ? Batch : 0),
                avgs(avg != DConstants::INVALID_INDEX ? Batch : 0);
            std::vector<uint8_t> mask(Batch);
            unsigned n = 0;
            bool nulls = false;
            auto flush = [&]() {
                if (!n)
                    return;
                int rc = api->push(session.get(), w, n, keys.data(), vals.data(),
                                   sums.empty() ? nullptr : sums.data(),
                                   avgs.empty() ? nullptr : avgs.data(),
                                   nulls ? mask.data() : nullptr, has_count);
                if (rc == 1)
                    retry = true;
                else if (rc)
                    throw ExecutorException("integer DISTINCT update failed");
                n = 0;
                nulls = false;
            };
            while (!retry) {
                c.Reset();
                scan.function.function(ctx.client, input, c);
                auto m = c.size();
                if (!m)
                    break;
                if (n + m > Batch)
                    flush();
                if (retry)
                    break;
                std::memset(mask.data() + n, 15, m);
                CopyIntDistinctAsI64(c.data[key], key_type, m, keys.data() + n, mask.data() + n, 1,
                                     nulls);
                CopyIntDistinctAsI64(c.data[dis], LogicalType::BIGINT, m, vals.data() + n,
                                     mask.data() + n, 2, nulls);
                if (!sums.empty())
                    CopyIntDistinctAsI64(c.data[sum], sum_type, m, sums.data() + n,
                                         mask.data() + n, 4, nulls);
                if (!avgs.empty())
                    CopyIntDistinctAsI64(c.data[avg], avg_type, m, avgs.data() + n,
                                         mask.data() + n, 8, nulls);
                n += m;
            }
            if (!retry)
                flush();
        } catch (...) {
            errors[w] = std::current_exception();
            retry = true;
        }
    };
    try {
        for (unsigned w = 1; w < workers; w++)
            threads.emplace_back(run, w);
        run(0);
    } catch (...) {
        retry = true;
        for (auto &t : threads)
            t.join();
        throw;
    }
    for (auto &t : threads)
        t.join();
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
    if (retry)
        return false;
    Group groups[64];
    unsigned n = 0;
    auto rc = api->finish(session.get(), p.grouped_limit + p.grouped_offset,
                          order_kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR, groups, &n);
    if (rc == 1)
        return false;
    if (rc)
        throw ExecutorException("integer DISTINCT finish failed");
    auto offset = std::min<unsigned>(p.grouped_offset, n);
    out.SetCardinality(n - offset);
    for (unsigned i = offset; i < n; i++) {
        const auto &g = groups[i];
        for (idx_t j = 0; j < p.grouped_output_sources.size(); j++) {
            auto s = p.grouped_output_sources[j];
            Value value;
            if (!s)
                value = (g.occupied & 2u) ? Value(key_type) : GroupedKeyValue(key_type, g.key);
            else
                switch (p.grouped_aggregates[s - 1].backend_spec.kind) {
                case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR:
                    value = Value::BIGINT(g.rows);
                    break;
                case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT:
                    value = Value::BIGINT(g.distinct);
                    break;
                case TQEX_GROUPED_AGGREGATE_KIND_SUM:
                    value = g.sum_n ? Value::HUGEINT(hugeint_t(int64_t(g.sum)))
                                    : Value(LogicalType::HUGEINT);
                    break;
                default:
                    value = g.avg_n ? Value::DOUBLE(double(int64_t(g.avg_sum)) / g.avg_n)
                                    : Value(LogicalType::DOUBLE);
                    break;
                }
            out.SetValue(j, i - offset, value);
        }
    }
    if (std::getenv("TQEX_INT_DISTINCT_TRACE"))
        std::fprintf(stderr, "TQEX_INT_DISTINCT complete groups_returned=%u\n", n - offset);
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "streaming_fixed_distinct");
    }
    return true;
}

} // namespace tqex
} // namespace duckdb
