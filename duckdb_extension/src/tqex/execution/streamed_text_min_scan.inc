// SPDX-License-Identifier: Apache-2.0
static bool TryStreamedTextMinScan(ExecutionContext &ctx, const NativePlan &plan,
                                  TqexExecutionSourceState &state, DataChunk &output) {
    if (plan.string_filters.size() != 2 || !NativeGroupedScanMorsel::SmallTextWindowEligible(plan, state) ||
        std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes()) < (128u << 20) ||
        !plan.scan->table_filters || !plan.aggregate_backend->SmallTextMinCountAPI()) return false;
    const idx_t m = plan.grouped_aggregates[0].string_min ? 0 : 1;
    const auto &scan = *plan.scan;
    const auto &original = scan.table_filters->filters;
    const auto key = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index : plan.grouped_keys[0].runtime_source_index;
    const auto text = plan.grouped_aggregates[m].runtime_input_index;
    if (key == text || original.size() != 2 || !original.count(key) || !original.count(text)) return false;
    const auto &left = *original.at(key);
    const auto &right = *original.at(text);
    if (left.filter_type != TableFilterType::CONSTANT_COMPARISON ||
        right.filter_type != TableFilterType::EXPRESSION_FILTER) return false;
    auto *expr = right.Cast<ExpressionFilter>().expr.get();
    if (!expr || expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const auto &fn = expr->Cast<BoundFunctionExpression>();
    using ScalarCallback = void (*)(DataChunk &, ExpressionState &, Vector &);
    const auto builtin = GetStringContains();
    const auto registered = builtin.function.target<ScalarCallback>();
    const auto actual = fn.function.function.target<ScalarCallback>();
    if (!registered || !actual || *registered != *actual || fn.bind_info) return false;
    const auto it = std::find_if(plan.string_filters.begin(), plan.string_filters.end(), [&](const NativeStringFilterSpec &p) {
        return p.input_index == text && p.kind == TQEX_STRING_PREDICATE_LIKE &&
               p.like_kind == TQEX_STRING_LIKE_CONTAINS && !p.negate && !p.literal.empty() && p.literal.size() <= 64;
    });
    if (it == plan.string_filters.end()) return false;
    auto api = plan.aggregate_backend->TextContainsAPI();
    if (!api) return false;
    TableFilterSet filtered;
    filtered.filters.emplace(key, left.Copy());
    auto runtime = CreateNativeScanRuntimeState(ctx, scan, &filtered);
    auto *global = runtime.global_state.get();
    if (!global) return false;
    const auto workers = NativeScanParallelThreads(plan, global, false);
    if (workers < 2 || workers > 8) return false;

    constexpr idx_t batch_rows = 32768, byte_target = 4u << 20, text_cap = 8u << 20;
    using Match = std::pair<Value, Value>;
    vector<vector<Match>> results(workers);
    vector<std::exception_ptr> errors(workers);
    vector<std::thread> threads;
    std::atomic<bool> retry{false};
    std::atomic<idx_t> matching_rows{0}, matching_bytes{0};
    auto run = [&](idx_t id) {
        try {
            TableFunctionInitInput init(scan.bind_data.get(), scan.column_ids, scan.projection_ids, &filtered);
            auto local = id ? scan.function.init_local(ctx, init, global) : std::move(runtime.local_state);
            if (!local) { retry.store(true); return; }
            struct Scope {
                const tqex_text_contains_api *api;
                void *worker;
                ~Scope() { if (worker) api->destroy(worker); }
            } filter{api, nullptr};
            TableFunctionInput in(scan.bind_data.get(), local.get(), global);
            DataChunk input;
            input.Initialize(ctx.client, scan.output_types);
            NativeHostColumnBuffer groups, texts;
            groups.Initialize(LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING, batch_rows);
            texts.Initialize(LogicalTypeId::VARCHAR, TQEX_BATCH_SCALAR_STRING, batch_rows);
            vector<uint8_t> matches;
            auto flush = [&]() {
                if (!texts.RowCount()) return;
                if (texts.StringByteSize() > text_cap || groups.StringByteSize() > text_cap) throw CompactScanLimit{};
                matches.resize(texts.RowCount());
                tqex_small_text packet{texts.StringOffsets(), texts.StringBytes(), texts.Validity(),
                    NumericCast<uint32_t>(texts.StringByteSize())};
                char err[256]{};
                const auto rc = api->match(&filter.worker, packet, NumericCast<uint32_t>(matches.size()),
                    it->literal.data(), NumericCast<uint32_t>(it->literal.size()), matches.data(), err);
                if (rc == TQEX_COMPACT_RETRY) throw CompactScanLimit{};
                if (rc != TQEX_COMPACT_OK) throw ExecutorException("text contains: %s", err);
                for (idx_t r = 0; r < matches.size(); ++r) {
                    if (!matches[r]) continue;
                    if (matching_rows.fetch_add(1) >= 8192) throw CompactScanLimit{};
                    const auto bytes = groups.StringOffsets()[r+1] - groups.StringOffsets()[r] +
                        texts.StringOffsets()[r+1] - texts.StringOffsets()[r];
                    if (matching_bytes.fetch_add(bytes) + bytes > text_cap) throw CompactScanLimit{};
                    results[id].emplace_back(groups.ValueAt(r, LogicalType::VARCHAR), texts.ValueAt(r, LogicalType::VARCHAR));
                }
                groups.Reset();
                texts.Reset();
            };
            while (!retry.load()) {
                input.Reset();
                scan.function.function(ctx.client, in, input);
                if (!input.size()) break;
                const auto measure = [&](idx_t slot) {
                    UnifiedVectorFormat fmt;
                    input.data[slot].ToUnifiedFormat(input.size(), fmt);
                    const auto *strings = UnifiedVectorFormat::GetData<string_t>(fmt);
                    idx_t bytes = 0;
                    for (idx_t r = 0; r < input.size(); ++r) {
                        const auto i = fmt.sel->get_index(r);
                        if (fmt.validity.RowIsValid(i)) bytes += strings[i].GetSize();
                    }
                    return bytes;
                };
                const auto group_bytes = measure(key), text_bytes = measure(text);
                if (group_bytes > text_cap || text_bytes > text_cap) throw CompactScanLimit{};
                if (groups.StringByteSize() + group_bytes > text_cap || texts.StringByteSize() + text_bytes > text_cap)
                    flush();
                groups.Append(input.data[key], input.size(), NumericCast<int64_t>(group_bytes));
                texts.Append(input.data[text], input.size(), NumericCast<int64_t>(text_bytes));
                if (texts.RowCount() >= batch_rows || texts.StringByteSize() >= byte_target ||
                    groups.StringByteSize() >= byte_target) flush();
            }
            if (!retry.load()) flush();
        } catch (const CompactScanLimit &) {
            retry.store(true);
        } catch (...) {
            retry.store(true);
            errors[id] = std::current_exception();
        }
    };
    try {
        for (idx_t id = 1; id < workers; ++id) threads.emplace_back(run, id);
        run(0);
    } catch (...) {
        retry.store(true);
        for (auto &thread : threads) thread.join();
        throw;
    }
    for (auto &thread : threads) thread.join();
    for (auto &error : errors) if (error) std::rethrow_exception(error);
    if (retry.load()) return false;
    if (std::getenv("TQEX_SMALL_GROUP_TRACE")) std::fprintf(stderr, "streamed text contains matched=%llu\n",
        static_cast<unsigned long long>(matching_rows.load()));
    if (!matching_rows.load()) {
        output.SetCardinality(0);
        return true;
    }
    NativeGroupedScanMorsel morsel(plan, state);
    for (const auto &matches : results)
        for (const auto &match : matches) morsel.AppendSmallTextMatch(key, text, match.first, match.second);
    return morsel.FinishSmallTextWindow(state, output);
}
