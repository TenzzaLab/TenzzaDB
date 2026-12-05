// SPDX-License-Identifier: Apache-2.0
namespace {
using namespace tqex_fixed_scan_reduce;

const API *FixedScanReduce(const NativePlan &plan) {
    if (!plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        plan.filter_program || !plan.filter_clauses.empty() || plan.filter_root_index >= 0 ||
        plan.fused_expression_program || !plan.string_filters.empty() ||
        !plan.varchar_dictionary_requests.empty())
        return nullptr;
    auto &table = plan.scan->bind_data->Cast<TableScanBindData>().table;
    if (!table.IsDuckTable() || !table.ParentCatalog().GetAttached().IsReadOnly())
        return nullptr;
    return plan.aggregate_backend.Metadata()->FixedScanReduceAPI();
}

unsigned FixedScanWorkers(ExecutionContext &ctx, const NativeScanRuntimeState &runtime) {
    if (!runtime.global_state || !runtime.local_state)
        return 0;
    return std::min<idx_t>({MaxWorkers, idx_t(TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
                            std::max<idx_t>(1, runtime.global_state->MaxThreads())});
}

// The candidate owns a separate scan cursor. An exhausted bound leaves the
// general executor's snapshot and scan position available for a retry.
template <class Consume>
bool RunFixedScanWorkers(ExecutionContext &ctx, const NativeScanSpec &scan,
                         const NativeScanRuntimeState &runtime, unsigned workers, Consume consume,
                         TableFilterSet *filters = nullptr) {
    std::atomic<bool> stop{false};
    std::array<std::exception_ptr, MaxWorkers> errors{};
    auto run = [&](unsigned worker) {
        try {
            auto *global = runtime.global_state.get();
            unique_ptr<LocalTableFunctionState> local;
            if (worker) {
                TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids,
                                            scan.projection_ids, filters ? filters : scan.table_filters.get());
                local = scan.function.init_local(ctx, init, global);
            }
            TableFunctionInput input(scan.bind_data.get(), worker ? local.get() : runtime.local_state.get(),
                                     global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            auto next = [&]() {
                if (stop.load(std::memory_order_relaxed))
                    return false;
                chunk.Reset();
                scan.function.function(ctx.client, input, chunk);
                return chunk.size() != 0;
            };
            if (!consume(worker, chunk, next))
                stop.store(true, std::memory_order_relaxed);
        } catch (...) {
            errors[worker] = std::current_exception();
            stop.store(true, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    std::exception_ptr start_error;
    try {
        for (unsigned worker = 1; worker < workers; ++worker)
            threads.emplace_back(run, worker);
        run(0);
    } catch (...) {
        stop.store(true, std::memory_order_relaxed);
        start_error = std::current_exception();
    }
    for (auto &thread : threads)
        thread.join();
    if (start_error)
        std::rethrow_exception(start_error);
    for (const auto &error : errors)
        if (error)
            std::rethrow_exception(error);
    return !stop.load();
}

void TraceFixedScanReduce(const char *path, uint64_t count) {
    const auto *trace = std::getenv("TQEX_FIXED_SCAN_REDUCE_TRACE");
    if (trace && std::strcmp(trace, "1") == 0)
        std::fprintf(stderr, "TQEX_FIXED_SCAN_REDUCE path=%s rows=%llu\n", path,
                     static_cast<unsigned long long>(count));
}

template <class T>
bool PushFixedIntegerPackets(ExecutionContext &ctx, const NativeScanSpec &scan,
                             const NativeScanRuntimeState &runtime, unsigned workers,
                             const API *api, void *gpu) {
    return RunFixedScanWorkers(ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            std::unique_ptr<T[]> values(new T[PacketRows]);
            std::unique_ptr<uint8_t[]> valid(new uint8_t[PacketRows]);
            unsigned size = 0;
            bool nullable = false;
            auto flush = [&]() {
                if (size && api->push_sum(gpu, worker, values.get(), nullable ? valid.get() : nullptr, size))
                    return false;
                size = 0;
                nullable = false;
                return true;
            };
            while (next()) {
                const auto rows = chunk.size();
                if (size + rows > PacketRows && !flush())
                    return false;
                UnifiedVectorFormat format;
                chunk.data[0].ToUnifiedFormat(rows, format);
                const auto *input = UnifiedVectorFormat::GetData<T>(format);
                const bool all_valid = format.validity.AllValid();
                if (!all_valid && !nullable) {
                    std::memset(valid.get(), 1, size);
                    nullable = true;
                }
                if (all_valid && !format.sel->IsSet()) {
                    std::memcpy(values.get() + size, input, rows * sizeof(T));
                    if (nullable)
                        std::memset(valid.get() + size, 1, rows);
                } else {
                    for (idx_t i = 0; i < rows; ++i) {
                        const auto j = format.sel->get_index(i);
                        const bool present = all_valid || format.validity.RowIsValid(j);
                        values[size + i] = present ? input[j] : 0;
                        if (nullable)
                            valid[size + i] = present;
                    }
                }
                size += rows;
            }
            return flush();
        });
}

bool TryFixedIntegerSum(ExecutionContext &ctx, const NativePlan &plan,
                        const TqexExecutionSourceState &state,
                        vector<tqex_aggregate_result> &results) {
    if (state.resident_cache_hit || plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        !plan.scan || plan.ungrouped_affine_outputs.empty() ||
        plan.aggregates.size() != 2 || plan.scan->output_types.size() != 1 ||
        !plan.scan->projection_ids.empty() || plan.scan->column_ids.size() != 1 ||
        plan.scan->column_ids[0].IsRowIdColumn() || ScanFiltersPushed(plan) ||
        !plan.expression_instructions.empty() || !plan.string_transforms.empty())
        return false;
    const auto &input_type = plan.scan->output_types[0];
    if (input_type != LogicalType::SMALLINT && input_type != LogicalType::INTEGER)
        return false;
    idx_t sum_index = DConstants::INVALID_INDEX, count_index = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < plan.aggregates.size(); ++i) {
        const auto &agg = plan.aggregates[i];
        if (agg.backend_spec.input_index != 0 || agg.input_type != input_type)
            return false;
        if (agg.backend_spec.kind == TQEX_AGGREGATE_KIND_SUM && agg.result_type == LogicalType::HUGEINT)
            sum_index = i;
        else if (agg.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_VALUE &&
                 agg.result_type == LogicalType::BIGINT)
            count_index = i;
    }
    if (sum_index == DConstants::INVALID_INDEX || count_index == DConstants::INVALID_INDEX)
        return false;
    const auto *api = FixedScanReduce(plan);
    if (!api)
        return false;
    const auto &scan = *plan.scan;
    const auto rows = scan.bind_data->Cast<TableScanBindData>().table.GetStorage().GetTotalRows();
    // Allow a small input to seed its existing single-batch prepared replay.
    if (state.resident_cache_build && rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS)
        return false;
    // Even if every INT32 has the same sign, the base sum fits in INT64.
    if (rows > (1ull << 27))
        return false;
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers)
        return false;
    const auto input_bytes = input_type == LogicalType::SMALLINT ? sizeof(int16_t) : sizeof(int32_t);
    plan.aggregate_backend.Wait();
    std::unique_ptr<void, decltype(api->destroy_sum)> gpu(
        api->create_sum(workers, input_bytes), api->destroy_sum);
    if (!gpu)
        return false;
    const bool completed = input_type == LogicalType::SMALLINT
        ? PushFixedIntegerPackets<int16_t>(ctx, scan, runtime, workers, api, gpu.get())
        : PushFixedIntegerPackets<int32_t>(ctx, scan, runtime, workers, api, gpu.get());
    if (!completed)
        return false;
    SumCount reduced{};
    if (api->finish_sum(gpu.get(), &reduced))
        return false;
    results.assign(2, {});
    auto &sum = results[sum_index];
    sum.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
    sum.int128_lower = static_cast<uint64_t>(reduced.sum);
    sum.int128_upper = reduced.sum < 0 ? -1 : 0;
    sum.is_null = reduced.count == 0;
    results[count_index].value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
    results[count_index].int64_value = reduced.count;
    TraceFixedScanReduce("affine_integer_sum", reduced.count);
    return true;
}

bool TryFixedTemporalCount(ExecutionContext &ctx, const NativePlan &plan,
                           const TqexExecutionSourceState &state, DataChunk &out) {
    if (state.resident_cache_hit || state.resident_cache_build || !ScanFiltersPushed(plan) ||
        plan.grouped_limit > STANDARD_VECTOR_SIZE || plan.grouped_having_count_greater_than >= 0 ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED)
        return false;
    NativeTemporalMinuteCountShape shape;
    string reason;
    if (!TryGetNativeTemporalMinuteCountShape(plan, shape, reason, true))
        return false;
    const auto *api = FixedScanReduce(plan);
    if (!api)
        return false;
    const auto &scan = *plan.scan;
    const auto runtime = CreateNativeScanRuntimeState(ctx, scan);
    const auto workers = FixedScanWorkers(ctx, runtime);
    if (!workers)
        return false;
    constexpr int64_t micros_per_minute = 60000000;
    constexpr int64_t null_bin = std::numeric_limits<int64_t>::max();
    std::array<std::vector<int64_t>, MaxWorkers> entries;
    std::atomic<idx_t> total{0};
    const auto completed = RunFixedScanWorkers(ctx, scan, runtime, workers,
        [&](unsigned worker, DataChunk &chunk, const std::function<bool()> &next) {
            auto &minutes = entries[worker];
            while (next()) {
                auto rows = chunk.size();
                if (total.fetch_add(rows, std::memory_order_relaxed) + rows > MaxTemporalRows)
                    return false;
                UnifiedVectorFormat format;
                chunk.data[shape.timestamp_source].ToUnifiedFormat(rows, format);
                const auto *values = UnifiedVectorFormat::GetData<timestamp_t>(format);
                for (idx_t i = 0; i < rows; ++i) {
                    const auto j = format.sel->get_index(i);
                    if (!format.validity.RowIsValid(j)) {
                        minutes.push_back(null_bin);
                        continue;
                    }
                    const auto time = values[j].value;
                    const auto minute = time / micros_per_minute - (time % micros_per_minute < 0);
                    // Infinite and unrepresentable boundary timestamps use the general expression.
                    if (time == null_bin || minute < std::numeric_limits<int64_t>::min() / micros_per_minute)
                        return false;
                    minutes.push_back(minute);
                }
            }
            return true;
        });
    if (!completed) {
        TraceFixedScanReduce("minute_count_scan_retry", total.load());
        return false;
    }
    if (!total.load()) {
        TraceFixedScanReduce("minute_count", 0);
        return true;
    }
    int64_t first = null_bin, last = -null_bin;
    for (const auto &minutes : entries) {
        for (auto minute : minutes) {
            if (minute == null_bin)
                continue;
            first = std::min(first, minute);
            last = std::max(last, minute);
        }
    }
    const auto span = first == null_bin ? 0 : last - first + 1;
    if (span >= MaxTemporalBins) {
        TraceFixedScanReduce("minute_count_range_bound", span);
        return false;
    }
    const auto null_slot = static_cast<uint32_t>(span);
    std::vector<uint32_t> bins;
    bins.reserve(total.load());
    for (const auto &minutes : entries)
        for (auto minute : minutes)
            bins.push_back(minute == null_bin ? null_slot : static_cast<uint32_t>(minute - first));
    plan.aggregate_backend.Wait();
    std::vector<uint32_t> counts(null_slot + 1);
    if (api->histogram(bins.data(), bins.size(), counts.size(), counts.data()))
        return false;

    const auto limit = static_cast<idx_t>(plan.grouped_limit);
    out.SetCardinality(limit);
    auto offset = static_cast<idx_t>(plan.grouped_offset);
    idx_t written = 0;
    auto emit = [&](uint32_t slot) {
        if (!counts[slot] || written == limit)
            return;
        if (offset) {
            --offset;
            return;
        }
        const auto value = slot == null_slot ? Value(LogicalType::TIMESTAMP)
            : Value::TIMESTAMP(timestamp_t((first + slot) * micros_per_minute));
        out.SetValue(0, written, value);
        out.SetValue(1, written++, Value::BIGINT(counts[slot]));
    };
    const auto nulls_first = plan.grouped_order_nulls_first[0];
    if (nulls_first)
        emit(null_slot);
    for (uint32_t i = 0; i < null_slot && written < limit; ++i)
        emit(plan.grouped_order_descending[0] ? null_slot - i - 1 : i);
    if (!nulls_first)
        emit(null_slot);
    out.SetCardinality(written);
    TraceFixedScanReduce("minute_count", total.load());
    return true;
}
}
