// SPDX-License-Identifier: Apache-2.0
bool TryFusedLengths(ExecutionContext &ctx, const NativePlan &p, TqexExecutionSourceState &state,
                     DataChunk &out) {
    using namespace tqex_length_avg;
    NativePreparedAvgWindowShape shape;
    if (!p.aggregate_backend || p.aggregate_backend->DeviceIndex() != 0 ||
        !TryGetPreparedAvgWindowShape(p, shape) || state.resident_cache_hit ||
        state.resident_cache_build ||
        state.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::OFF ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !p.scan->projection_ids.empty() || !p.filter_clauses.empty() || p.filter_program ||
        p.fused_expression_program || p.grouped_keys[0].logical_type != LogicalType::INTEGER ||
        p.string_filters.size() != 1 || p.grouped_limit > FLWindow)
        return false;
    auto &f = p.string_filters[0];
    if (f.kind != TQEX_STRING_PREDICATE_NE || f.negate || !f.literal.empty() ||
        f.input_index != p.string_transforms[0].input_index)
        return false;
    auto &scan = *p.scan;
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.GetStorage().GetTotalRows() > (1ULL << 27))
        return false;
    const auto *api = p.aggregate_backend->LengthAvgAPI();
    if (!api)
        return false;
    // A fresh cursor leaves the generic cursor untouched if either bound is exceeded.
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
            std::unique_ptr<FLEntry[]> rows(new FLEntry[FLRows]);
            std::unique_ptr<uint8_t[]> bytes(new uint8_t[FLBytes]);
            unsigned nr = 0, nb = 0;
            auto flush = [&]() {
                if (nr && api->push(session.get(), w, rows.get(), nr, bytes.get(), nb))
                    throw ExecutorException("fused length push failed");
                nr = nb = 0;
            };
            while (!retry.load()) {
                chunk.Reset();
                scan.function.function(ctx.client, in, chunk);
                if (!chunk.size())
                    break;
                UnifiedVectorFormat a, b;
                chunk.data[shape.spec.key_slot].ToUnifiedFormat(chunk.size(), a);
                chunk.data[shape.spec.value_slot].ToUnifiedFormat(chunk.size(), b);
                auto ks = reinterpret_cast<const int32_t *>(a.data);
                auto ss = reinterpret_cast<const string_t *>(b.data);
                for (idx_t i = 0; i < chunk.size(); ++i) {
                    auto j = a.sel->get_index(i), k = b.sel->get_index(i);
                    unsigned m = b.validity.RowIsValid(k) ? ss[k].GetSize() : 0;
                    if (m > FLBytes) {
                        retry.store(true);
                        return;
                    }
                    if (nr == FLRows || nb + m > FLBytes)
                        flush();
                    if (m)
                        std::memcpy(bytes.get() + nb, ss[k].GetData(), m);
                    nb += m;
                    const bool valid = a.validity.RowIsValid(j);
                    rows[nr++] = {valid ? uint32_t(ks[j]) : 0u, nb | (valid ? 0u : 0x80000000u)};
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
                         src == 0 ? (r.key == (1ULL << 32) + 1
                                         ? Value(LogicalType::INTEGER)
                                         : Value::INTEGER(int32_t(uint32_t(r.key - 1))))
                         : src == 1 + shape.avg_aggregate_index
                             ? Value::DOUBLE(double(r.sum) / double(r.count))
                             : Value::BIGINT(r.count));
        }
    }
    if (std::getenv("TQEX_LENGTH_AVG_TRACE"))
        std::fprintf(stderr, "TQEX_LENGTH_AVG complete candidates=%u\n", n);
    return true;
}
