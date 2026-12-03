// SPDX-License-Identifier: Apache-2.0
Value GroupedKeyValue(const LogicalType &type, int64_t group_id);

bool TryNumericStream(ExecutionContext &ctx, const NativePlan &p, TqexExecutionSourceState &state,
                      DataChunk &out) {
    using namespace tqex_numeric_count;
    const bool small = p.scan && p.scan->output_types.size() == 1 &&
                       p.scan->output_types[0] == LogicalType::SMALLINT;
    const bool integer = p.scan && p.scan->output_types.size() == 1 &&
                         p.scan->output_types[0] == LogicalType::INTEGER;
    const auto count_source = GroupedAggregateSourceOffset(p);
    const bool full = small && p.grouped_limit == -1 && p.grouped_offset == 0;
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
        !p.filter_clauses.empty() ||
        p.filter_program || p.fused_expression_program || !p.string_filters.empty() ||
        !p.expression_instructions.empty() || (!full && p.grouped_limit < 1) ||
        p.grouped_limit > 1024 || p.grouped_offset < 0 || p.grouped_offset > 1024 ||
        state.resident_cache_hit || state.resident_cache_build ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        (!integer && state.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::OFF) ||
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
    auto bound = bind.table.GetStorage().GetTotalRows();
    if (bound > MaxRows)
        return false;
    if (std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes()) < (1ull << 30))
        return false;
    const auto *api = p.aggregate_backend->NumericCountAPI();
    if (!api)
        return false;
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
    return true;
}
