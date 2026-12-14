// SPDX-License-Identifier: Apache-2.0
// Top-level ReadNativeData dispatcher, ungrouped/linear/join paths.
#include "runtime/exec_internal.hpp"
#include "storage/tzdb_cpu_exec.hpp"
#ifdef TQEX_PACKED_VARCHAR_130
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "duckdb/common/bitpacking.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/table/column_data.hpp"
#endif

namespace duckdb {
namespace tqex {
namespace exec_detail {

namespace {

#ifdef TQEX_PACKED_VARCHAR_130
bool IsLinearMultiAggFixedType(const LogicalType &lt) {
    const LogicalTypeId id = lt.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
           id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT ||
           id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
           id == LogicalTypeId::TIMESTAMP_TZ;
}

bool ExtractLinearTableFilterToMultiAgg(
    const TableFilter &tf, uint32_t col_id, const LogicalType &col_type,
    std::vector<tqex_gpu_store::TqexGpuMultiAggFilter> &out, int depth) {
    if (depth > 8) return false;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter ||
               ExtractLinearTableFilterToMultiAgg(*opt.child_filter, col_id, col_type, out,
                                                  depth + 1);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0u; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) continue;
            if (!ExtractLinearTableFilterToMultiAgg(*conj.child_filters[i], col_id, col_type, out,
                                                    depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (!IsLinearMultiAggFixedType(col_type)) {
        return false;
    }
    if (tf.filter_type == TableFilterType::IS_NULL ||
        tf.filter_type == TableFilterType::IS_NOT_NULL) {
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = col_id;
        f.pred_op = (tf.filter_type == TableFilterType::IS_NULL)
                        ? tqex_gpu_store::MA_PRED_IS_NULL
                        : tqex_gpu_store::MA_PRED_IS_NOT_NULL;
        f.val = 0LL;
        out.push_back(f);
        return true;
    }
    if (tf.filter_type == TableFilterType::CONSTANT_COMPARISON) {
        const auto &cf = tf.Cast<ConstantFilter>();
        int64_t cv = 0LL;
        if (!TqexExtractIntConstant(cf.constant, cv)) {
            return false;
        }
        int32_t op = -1;
        switch (cf.comparison_type) {
        case ExpressionType::COMPARE_EQUAL: op = tqex_gpu_store::MA_PRED_EQ; break;
        case ExpressionType::COMPARE_NOTEQUAL: op = tqex_gpu_store::MA_PRED_NE; break;
        case ExpressionType::COMPARE_LESSTHAN: op = tqex_gpu_store::MA_PRED_LT; break;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_LE; break;
        case ExpressionType::COMPARE_GREATERTHAN: op = tqex_gpu_store::MA_PRED_GT; break;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO: op = tqex_gpu_store::MA_PRED_GE; break;
        default: return false;
        }
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = col_id;
        f.pred_op = op;
        f.val = cv;
        out.push_back(f);
        return true;
    }
    return false;
}
#endif

bool TryGpuLinearAggregateScan(ExecutionContext &context, DataChunk &chunk,
                               const NativePlan &plan,
                               TqexClientContextState *hook_state) {
#ifdef TQEX_PACKED_VARCHAR_130
    if (!plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        !plan.aggregate_backend || !plan.aggregate_backend.Metadata() ||
        plan.aggregate_backend.Metadata()->DeviceIndex() != 0) {
        return false;
    }
    if (plan.linear_aggregate_specs.empty() ||
        plan.linear_aggregate_specs.size() != plan.types.size() ||
        plan.types.size() != chunk.ColumnCount()) {
        return false;
    }
    if (!plan.string_filters.empty() || plan.filter_program) {
        return false;
    }
    if (!plan.linear_filter_fusion_selected &&
        (!plan.filter_clauses.empty() || plan.filter_root_index >= 0)) {
        return false;
    }
    if (plan.linear_input_scalar_type != TQEX_LINEAR_AGGREGATE_SCALAR_INT32 &&
        plan.linear_input_scalar_type != TQEX_LINEAR_AGGREGATE_SCALAR_INT64) {
        return false;
    }
    for (idx_t i = 0; i < plan.types.size(); ++i) {
        if (plan.types[i].id() != LogicalTypeId::HUGEINT) {
            return false;
        }
    }

    auto &scan = *plan.scan;
    if (plan.linear_input_index >= scan.output_types.size()) {
        return false;
    }
    const idx_t col_id_slot =
        scan.projection_ids.empty()
            ? plan.linear_input_index
            : (plan.linear_input_index < scan.projection_ids.size()
                   ? static_cast<idx_t>(scan.projection_ids[plan.linear_input_index])
                   : scan.column_ids.size());
    if (col_id_slot >= scan.column_ids.size()) {
        return false;
    }
    const auto &cid = scan.column_ids[col_id_slot];
    if (cid.IsRowIdColumn() || cid.IsVirtualColumn()) {
        return false;
    }
    const LogicalType &col_type = scan.output_types[plan.linear_input_index];
    if (col_type.id() != LogicalTypeId::TINYINT && col_type.id() != LogicalTypeId::SMALLINT &&
        col_type.id() != LogicalTypeId::INTEGER && col_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    auto &table_entry = scan.bind_data->Cast<TableScanBindData>().table;
    if (!table_entry.IsDuckTable()) {
        return false;
    }
    auto &dt = table_entry.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(context.client, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(context.client, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    const auto *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->res_fixed_reduce || !TqexGpuStoreEnabled()) {
        return false;
    }

    const StorageIndex si = ResolveLateFetchStorageIndex(dt, cid);

    // Extract optional pushed table filters / fused linear filter predicate into MultiAgg filters.
    std::vector<tqex_gpu_store::TqexGpuMultiAggFilter> ma_filters;
    std::vector<GpuFixedCompColSpec> req_cols;
    req_cols.push_back(GpuFixedCompColSpec(si, col_type));
    if (scan.table_filters && !scan.table_filters->filters.empty()) {
        for (auto it = scan.table_filters->filters.begin();
             it != scan.table_filters->filters.end(); ++it) {
            if (!it->second) continue;
            const idx_t tf_slot = it->first;
            if (tf_slot >= scan.column_ids.size() || scan.column_ids[tf_slot].IsVirtualColumn()) {
                return false;
            }
            const StorageIndex fsi = ResolveLateFetchStorageIndex(dt, scan.column_ids[tf_slot]);
            const LogicalType ftype = dt.GetColumn(scan.column_ids[tf_slot].ToLogical()).GetType();
            if (!ExtractLinearTableFilterToMultiAgg(
                    *it->second, static_cast<uint32_t>(fsi.GetPrimaryIndex()), ftype, ma_filters,
                    0)) {
                return false;
            }
            req_cols.push_back(GpuFixedCompColSpec(fsi, ftype));
        }
    }
    if (plan.linear_filter_fusion_selected) {
        int32_t op = -1;
        switch (plan.linear_filter_compare_kind) {
        case TQEX_FILTER_COMPARE_EQ: op = tqex_gpu_store::MA_PRED_EQ; break;
        case TQEX_FILTER_COMPARE_NE: op = tqex_gpu_store::MA_PRED_NE; break;
        case TQEX_FILTER_COMPARE_LT: op = tqex_gpu_store::MA_PRED_LT; break;
        case TQEX_FILTER_COMPARE_LE: op = tqex_gpu_store::MA_PRED_LE; break;
        case TQEX_FILTER_COMPARE_GT: op = tqex_gpu_store::MA_PRED_GT; break;
        case TQEX_FILTER_COMPARE_GE: op = tqex_gpu_store::MA_PRED_GE; break;
        default: return false;
        }
        tqex_gpu_store::TqexGpuMultiAggFilter f;
        f.col_id = static_cast<uint32_t>(si.GetPrimaryIndex());
        f.pred_op = op;
        f.val = plan.linear_filter_int64_value;
        ma_filters.push_back(f);
    }
    if (static_cast<int32_t>(ma_filters.size()) > tqex_gpu_store::TQEX_GPU_MULTI_AGG_MAX_FILTERS) {
        return false;
    }
    if (!ma_filters.empty() && !store->res_grouped_fixed_multi_agg) {
        return false;
    }

    // O(num_rgs) metadata fast-path for unfiltered SUM(scale * x + offset) when optional `.tzdb`
    // per-RG exact 128-bit sums are opted in (zero column data load).
    if (ma_filters.empty()) {
        tqex::RowGroupCollectionView rg_view;
        std::vector<StorageIndex> empty_cols;
        tqex::RowGroupPruner::TableAggSummary summary;
        if (rg_view.Init(context.client, dt, empty_cols) &&
            tqex::RowGroupPruner::ComputeTableAggSummaryView(rg_view, si.GetPrimaryIndex(),
                                                             col_type, summary) &&
            summary.valid && summary.has_sum) {
            hugeint_t base_sum;
            base_sum.lower = summary.sum_lo;
            base_sum.upper = summary.sum_hi;
            vector<Value> out_values;
            out_values.reserve(plan.linear_aggregate_specs.size());
            bool ovf = false;
            for (idx_t i = 0; i < plan.linear_aggregate_specs.size(); ++i) {
                if (summary.valid_count == 0ULL) {
                    out_values.push_back(Value(plan.types[i]));
                    continue;
                }
                const auto &spec = plan.linear_aggregate_specs[i];
                hugeint_t scaled_sum;
                hugeint_t offset_term;
                if (!Hugeint::TryMultiply(Hugeint::Convert(spec.scale), base_sum, scaled_sum) ||
                    !Hugeint::TryMultiply(Hugeint::Convert(spec.offset),
                                          Hugeint::Convert(static_cast<int64_t>(summary.valid_count)),
                                          offset_term) ||
                    !Hugeint::TryAddInPlace(scaled_sum, offset_term)) {
                    ovf = true;
                    break;
                }
                out_values.push_back(Value::HUGEINT(scaled_sum));
            }
            if (!ovf) {
                tqex::AddStorageRgPruned(static_cast<int64_t>(summary.total_rgs));
                chunk.SetCardinality(1);
                for (idx_t i = 0; i < out_values.size(); ++i) {
                    chunk.SetValue(i, 0, out_values[i]);
                }
                if (hook_state != nullptr) {
                    hook_state->RecordExecutionPath("fused", "ungrouped_fixed_aggregate");
                }
                return true;
            }
        }
    }

    const uint64_t th = TqexGpuTableHash(dt);
    plan.aggregate_backend.Wait();
    if (req_cols.size() == 1u) {
        if (!EnsureGpuFixedCompColumn(context.client, dt, th, total_rows, si, col_type, store)) {
            return false;
        }
    } else {
        if (!EnsureGpuFixedCompColumns(context.client, dt, th, total_rows, req_cols, store)) {
            return false;
        }
    }

    // Execute ONE genuine GPU scan computing exact 128-bit SUM(x) and non-null COUNT(x).
    hugeint_t base_sum;
    base_sum.lower = 0ULL;
    base_sum.upper = 0LL;
    int64_t base_count = 0LL;
    if (ma_filters.empty()) {
        tqex_tcr_fused::FixedReduceResult reduced{};
        const int rc = store->res_fixed_reduce(
            th, total_rows, static_cast<uint32_t>(si.GetPrimaryIndex()), 0u,
            tqex_gpu_store::RES_OP_REDUCE_1COL, tqex_tcr_fused::PRED_NE, 0, &reduced);
        if (rc != 0) {
            return false;
        }
        const hugeint_t shift32 = Hugeint::Convert(static_cast<int64_t>(1LL << 32));
        base_sum = Hugeint::Convert(reduced.sum0_lo);
        hugeint_t hi_shifted;
        if (!Hugeint::TryMultiply(Hugeint::Convert(reduced.sum0_hi), shift32, hi_shifted) ||
            !Hugeint::TryAddInPlace(base_sum, hi_shifted)) {
            return false;
        }
        base_count = reduced.count0;
    } else {
        tqex_gpu_store::TqexGpuMultiAggSpec agg_spec;
        std::memset(&agg_spec, 0, sizeof(agg_spec));
        agg_spec.kind = tqex_gpu_store::MA_AGG_SUM_I64;
        agg_spec.col_id = static_cast<uint32_t>(si.GetPrimaryIndex());
        uint64_t out_lo = 0ULL;
        int64_t out_hi = 0LL;
        int64_t out_cnt = 0LL;
        int out_groups = 0;
        const int rc = store->res_grouped_fixed_multi_agg(
            th, total_rows, ma_filters.data(), static_cast<int>(ma_filters.size()), nullptr, 0,
            &agg_spec, 1, nullptr, nullptr, &out_lo, &out_hi, &out_cnt, 1, &out_groups);
        if (rc != 0 || out_groups != 1) {
            return false;
        }
        base_sum.lower = out_lo;
        base_sum.upper = out_hi;
        base_count = out_cnt;
    }

    // Algebraic CSE: derive every SUM(scale * x + offset) = scale * SUM(x) + offset * COUNT(x)
    // in exact 128-bit arithmetic with overflow and NULL checking.
    vector<Value> out_values;
    out_values.reserve(plan.linear_aggregate_specs.size());
    for (idx_t i = 0; i < plan.linear_aggregate_specs.size(); ++i) {
        if (base_count == 0LL) {
            out_values.push_back(Value(plan.types[i]));
            continue;
        }
        const auto &spec = plan.linear_aggregate_specs[i];
        hugeint_t scaled_sum;
        hugeint_t offset_term;
        if (!Hugeint::TryMultiply(Hugeint::Convert(spec.scale), base_sum, scaled_sum) ||
            !Hugeint::TryMultiply(Hugeint::Convert(spec.offset), Hugeint::Convert(base_count),
                                  offset_term) ||
            !Hugeint::TryAddInPlace(scaled_sum, offset_term)) {
            return false;
        }
        out_values.push_back(Value::HUGEINT(scaled_sum));
    }

    chunk.SetCardinality(1);
    for (idx_t i = 0; i < out_values.size(); ++i) {
        chunk.SetValue(i, 0, out_values[i]);
    }
    if (hook_state != nullptr) {
        hook_state->RecordExecutionPath("fused", "ungrouped_fixed_aggregate");
    }
    return true;
#else
    (void)context;
    (void)chunk;
    (void)plan;
    (void)hook_state;
    return false;
#endif
}

SourceResultType ExecuteUngroupedAggregateScanPath(
    ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input,
    const NativePlan *native_plan, TqexExecutionSourceState &state,
    const shared_ptr<TqexClientContextState> &hook_state) {
    if (state.fast_min_max_from_storage) {
        if (state.fast_min_max_values.size() != chunk.ColumnCount()) {
            throw InternalException(
                "native storage MIN/MAX result arity differs");
        }
        chunk.SetCardinality(1);
        for (idx_t column = 0; column < chunk.ColumnCount();
             ++column) {
            chunk.SetValue(column, 0,
                           state.fast_min_max_values[column]);
        }
        hook_state->RecordExecutionPath("fused", "storage_minmax");
        hook_state->RecordNativeProfile(0, 0, 0);
        return SourceResultType::FINISHED;
    }
    if (state.prepared_ungrouped_enabled) {
        auto &cached = state.resident_cache_entry->batches[0];
        // Opt-in replay phase trace; see TQEX_PREPARED_UNGROUPED_TRACE.
        // The recorded compute figure for a captured replay bundles
        // batch reset, native replay, export and admission re-checks,
        // so it cannot attribute a slow warm replay on its own.
        const auto *trace_setting =
            std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
        const bool ungrouped_trace =
            trace_setting && std::strcmp(trace_setting, "1") == 0;
        const auto phase_start = std::chrono::steady_clock::now();
        auto phase_truncate = phase_start;
        auto phase_reset = phase_start;
        auto phase_execute = phase_start;
        native_plan->aggregate_backend->TruncateBatchColumns(cached.batch, cached.raw_column_count);
        if (ungrouped_trace) phase_truncate = std::chrono::steady_clock::now();
        native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
        if (ungrouped_trace) phase_reset = std::chrono::steady_clock::now();
        state.aggregate_results = ExecutePreparedUngroupedAggregateSQL(*native_plan,
            state.prepared_ungrouped_shape, cached.batch, *cached.prepared_ungrouped_aggregate);
        if (ungrouped_trace) phase_execute = std::chrono::steady_clock::now();
        const auto &cache = *cached.prepared_ungrouped_aggregate;
        const auto metrics = native_plan->aggregate_backend->PreparedUngroupedAggregateMetrics(*cache.program);
        const auto phase_end = std::chrono::steady_clock::now();
        MaterializeUngroupedAggregateResults(*native_plan, state.aggregate_results, chunk);
        const auto phase_materialize = std::chrono::steady_clock::now();
        if (ungrouped_trace) {
            const auto micros = [](const std::chrono::steady_clock::time_point &from,
                                   const std::chrono::steady_clock::time_point &to) {
                return std::chrono::duration_cast<
                           std::chrono::duration<double, std::micro>>(to - from)
                    .count();
            };
            std::fprintf(stderr,
                "TQEX_PREPARED_UNGROUPED_TRACE phase=operator rows=%lld specs=%zu "
                "truncate_us=%.1f selection_reset_us=%.1f execute_us=%.1f metrics_us=%.1f "
                "materialize_us=%.1f host_total_us=%.1f\n",
                static_cast<long long>(cached.row_count),
                static_cast<size_t>(native_plan->aggregates.size()),
                micros(phase_start, phase_truncate),
                micros(phase_truncate, phase_reset),
                micros(phase_reset, phase_execute),
                micros(phase_execute, phase_end),
                micros(phase_end, phase_materialize),
                micros(phase_start, phase_materialize));
        }
        hook_state->RecordNativeProfile(0, 0, NumericCast<idx_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                phase_end - phase_start).count()));
        hook_state->RecordCudaGraph(native_plan->cuda_graph_policy, true, true,
            metrics.last_replay_used_graph != 0, NumericCast<idx_t>(metrics.replay_count),
            "PREPARED_UNGROUPED_AGGREGATE_REPLAY");
        hook_state->RecordAggregateBatchCache(true,
            state.resident_cache_entry->byte_size + cache.reservation.Bytes());
        return SourceResultType::FINISHED;
    }
    const char *ungrouped_fused_family = nullptr;
    if (TryTlFixedScanReduce(context, *native_plan, state, state.aggregate_results)) {
        ungrouped_fused_family = "ungrouped_fixed_aggregate";
    } else if (TryTlDistinctI64Scan(context, *native_plan, state, state.aggregate_results)) {
        ungrouped_fused_family = "ungrouped_fixed_distinct";
    } else if (TryTlStringDistinctScan(context, *native_plan, state, state.aggregate_results)) {
        ungrouped_fused_family = "ungrouped_string_distinct";
    } else if (TryTlStringContainsCountScan(context, *native_plan, state, state.aggregate_results)) {
        ungrouped_fused_family = "filtered_string_contains_count";
    } else if (TryFixedIntegerSum(context, *native_plan, state, state.aggregate_results)) {
        ungrouped_fused_family = "streaming_fixed_integer_sum";
    }
    if (ungrouped_fused_family != nullptr) {
        hook_state->RecordExecutionPath("fused", ungrouped_fused_family);
        MaterializeUngroupedAggregateResults(*native_plan, state.aggregate_results, chunk);
        return SourceResultType::FINISHED;
    }
    input.local_state.Cast<TqexExecutionLocalSourceState>().EnsureInitialized(
        context, state, *native_plan);
    if (state.ungrouped_aggregate_deferred) {
        state.InitializeUngroupedAggregateState(*native_plan);
        state.ungrouped_aggregate_deferred = false;
    }
    idx_t scan_time_ns = 0;
    idx_t append_time_ns = 0;
    idx_t compute_time_ns = 0;
    vector<int64_t> exact_string_distinct_cardinality(
        native_plan->aggregates.size(), -1);
    bool resident_replay_required = false;
    const auto full_unfiltered_scan =
        state.resident_cache_entry &&
        native_plan->filter_root_index < 0 &&
        native_plan->filter_clauses.empty() &&
        native_plan->string_filters.empty();
    for (idx_t aggregate_index = 0;
         aggregate_index < native_plan->aggregates.size();
         aggregate_index++) {
        const auto &aggregate =
            native_plan->aggregates[aggregate_index];
        if (full_unfiltered_scan && aggregate.string_distinct &&
            aggregate.backend_spec.input_index >= 0) {
            const auto request =
                state.WarmVarcharDictionaryRequest(
                    NumericCast<idx_t>(
                        aggregate.backend_spec.input_index));
            if (request &&
                request->handle.Semantics() ==
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                request->handle.Cardinality() >= 0) {
                exact_string_distinct_cardinality
                    [aggregate_index] =
                        request->handle.Cardinality();
                continue;
            }
        }
        resident_replay_required = true;
    }
    if (state.resident_cache_hit || !resident_replay_required) {
        auto phase_start = std::chrono::steady_clock::now();
        if (resident_replay_required) {
            D_ASSERT(state.resident_cache_entry);
            for (auto &cached : state.resident_cache_entry->batches) {
                if (!resident_replay_required) {
                    break;
                }
                native_plan->aggregate_backend->ResetBatchSelection(cached.batch);
                ApplyPreparedScalarPrograms(
                    *native_plan, state, cached.batch,
                    cached.resident_slots, &cached);
                state.UpdateUngroupedAggregates(
                    *native_plan, cached.batch, cached.resident_slots,
                    &exact_string_distinct_cardinality);
            }
        }
        compute_time_ns = NumericCast<idx_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - phase_start)
                .count());
    } else {
        const auto &scan = state.EffectivePrimaryScan(*native_plan->scan);
        const auto fold_slot = FoldableStringDistinctSlot(*native_plan, state);
        auto parallel_threads = NativeScanParallelThreads(
            *native_plan, state.scan_global_state.get(),
            state.DictionaryCodedGroupKeysAvailable(*native_plan), fold_slot != DConstants::INVALID_INDEX);
        if (fold_slot != DConstants::INVALID_INDEX) {
            const auto threads = TaskScheduler::GetScheduler(context.client).NumberOfThreads();
            parallel_threads = std::min<idx_t>(parallel_threads, threads > 1 ? threads - 1 : 1);
        }
        auto phase_start = std::chrono::steady_clock::now();
        if (parallel_threads > 1) {
            auto &local_state =
                input.local_state.Cast<TqexExecutionLocalSourceState>();
            NativeScanMorsel morsel(*native_plan, state);
            ParallelChunkScan scan_source(
                context, scan, state.scan_global_state.get(),
                parallel_threads, local_state.scan_local_state.get(),
                morsel.RequiresRawStrings(), nullptr, nullptr, nullptr, fold_slot);
            while (auto *scan_chunk = scan_source.Next()) {
                if (morsel.WouldExceedStringBudget(*scan_chunk)) {
                    morsel.Flush(state);
                }
                morsel.Append(*scan_chunk);
                if (morsel.Full()) {
                    morsel.Flush(state);
                }
            }
            morsel.Flush(state);
        } else {
            auto &local_state =
                input.local_state.Cast<TqexExecutionLocalSourceState>();
            DataChunk scan_chunk;
            scan_chunk.Initialize(context.client, scan.output_types);
            NativeScanMorsel morsel(*native_plan, state);
            sel_t fold_indices[STANDARD_VECTOR_SIZE];
            SelectionVector fold_selection(fold_indices);
            while (true) {
                scan_chunk.Reset();
                TableFunctionInput function_input(
                    scan.bind_data.get(),
                    local_state.scan_local_state.get(),
                    state.scan_global_state.get());
                auto chunk_start = std::chrono::steady_clock::now();
                scan.function.function(context.client, function_input,
                                       scan_chunk);
                scan_time_ns += NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - chunk_start)
                        .count());
                if (scan_chunk.size() == 0) {
                    break;
                }
                chunk_start = std::chrono::steady_clock::now();
                if (fold_slot != DConstants::INVALID_INDEX)
                    FoldRepeatedString(scan_chunk, fold_slot, fold_selection);
                if (morsel.WouldExceedStringBudget(scan_chunk)) {
                    append_time_ns += NumericCast<idx_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - chunk_start)
                            .count());
                    chunk_start = std::chrono::steady_clock::now();
                    morsel.Flush(state);
                    compute_time_ns += NumericCast<idx_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - chunk_start)
                            .count());
                    chunk_start = std::chrono::steady_clock::now();
                }
                morsel.Append(scan_chunk);
                append_time_ns += NumericCast<idx_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - chunk_start)
                        .count());
                if (morsel.Full()) {
                    chunk_start = std::chrono::steady_clock::now();
                    morsel.Flush(state);
                    compute_time_ns += NumericCast<idx_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - chunk_start)
                            .count());
                }
            }
            morsel.Flush(state);
        }
        compute_time_ns += NumericCast<idx_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - phase_start)
                .count());
    }
    state.CompleteVarcharDictionaryBuilds(*native_plan);
    auto phase_start = std::chrono::steady_clock::now();
    state.aggregate_results = native_plan->aggregate_backend->Finalize(
        state.aggregate_state, native_plan->aggregates.size());
    compute_time_ns += NumericCast<idx_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - phase_start)
            .count());
    hook_state->RecordNativeProfile(scan_time_ns, append_time_ns,
                                    compute_time_ns);
    for (idx_t aggregate_index = 0;
         aggregate_index < native_plan->aggregates.size(); aggregate_index++) {
        auto &result = state.aggregate_results[aggregate_index];
        if (native_plan->aggregates[aggregate_index].string_distinct) {
            D_ASSERT(aggregate_index < state.string_distinct_programs.size());
            result = {};
            result.status = 0;
            result.is_null = 0;
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
            result.int64_value =
                exact_string_distinct_cardinality[aggregate_index] >= 0
                    ? exact_string_distinct_cardinality[aggregate_index]
                    : native_plan->aggregate_backend
                          ->FinalizeStringDistinct(
                              *state.string_distinct_programs
                                   [aggregate_index]);
        } else if (native_plan->aggregates[aggregate_index].decimal_product_sum) {
            D_ASSERT(aggregate_index < state.decimal_product_sum_programs.size());
            const auto decimal_result =
                native_plan->aggregate_backend->FinalizeDecimalProductSum(
                    *state.decimal_product_sum_programs[aggregate_index]);
            result = {};
            result.status = decimal_result.status;
            result.is_null = decimal_result.is_null;
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
            result.int128_lower = decimal_result.int128_lower;
            result.int128_upper = decimal_result.int128_upper;
        }
    }
    MaterializeUngroupedAggregateResults(*native_plan, state.aggregate_results, chunk);
    state.CompleteResidentCacheBuild();
    state.MaybePrewarmPreparedUngroupedAggregate(context.client, *native_plan);
    return SourceResultType::FINISHED;
}

SourceResultType ExecuteLinearAggregateScanPath(
    ExecutionContext &context, DataChunk &chunk, OperatorSourceInput &input,
    const NativePlan *native_plan, TqexExecutionSourceState &state,
    const shared_ptr<TqexClientContextState> &hook_state) {
    if (TryGpuLinearAggregateScan(context, chunk, *native_plan, hook_state.get())) {
        return SourceResultType::FINISHED;
    }
    if (!state.linear_aggregate_program) {
        if (native_plan->linear_filter_fusion_selected) {
            state.linear_aggregate_program =
                native_plan->aggregate_backend->CreateFilteredLinearAggregate(
                    native_plan->linear_aggregate_specs,
                    native_plan->linear_input_scalar_type,
                    native_plan->linear_filter_compare_kind,
                    native_plan->linear_filter_int64_value,
                    native_plan->linear_filter_double_value);
        } else {
            state.linear_aggregate_program =
                native_plan->aggregate_backend->CreateLinearAggregate(
                    native_plan->linear_aggregate_specs,
                    native_plan->linear_input_scalar_type);
        }
    }
    const auto &scan = state.EffectivePrimaryScan(*native_plan->scan);
    const auto parallel_threads = NativeScanParallelThreads(
        *native_plan, state.scan_global_state.get(),
        state.DictionaryCodedGroupKeysAvailable(*native_plan));
    if (parallel_threads > 1) {
        auto &local_state =
            input.local_state.Cast<TqexExecutionLocalSourceState>();
        NativeScanMorsel morsel(*native_plan, state);
        ParallelChunkScan scan_source(
            context, scan, state.scan_global_state.get(),
            parallel_threads, local_state.scan_local_state.get(),
            morsel.RequiresRawStrings());
        while (auto *scan_chunk = scan_source.Next()) {
            morsel.Append(*scan_chunk);
            if (morsel.Full()) {
                morsel.Flush(state);
            }
        }
        morsel.Flush(state);
    } else {
        auto &local_state =
            input.local_state.Cast<TqexExecutionLocalSourceState>();
        DataChunk scan_chunk;
        scan_chunk.Initialize(context.client, scan.output_types);
        NativeScanMorsel morsel(*native_plan, state);
        while (true) {
            scan_chunk.Reset();
            TableFunctionInput function_input(
                scan.bind_data.get(),
                local_state.scan_local_state.get(),
                state.scan_global_state.get());
            scan.function.function(context.client, function_input,
                                   scan_chunk);
            if (scan_chunk.size() == 0) {
                break;
            }
            morsel.Append(scan_chunk);
            if (morsel.Full()) {
                morsel.Flush(state);
            }
        }
        morsel.Flush(state);
    }
    state.linear_aggregate_results = native_plan->aggregate_backend->FinalizeLinear(
        *state.linear_aggregate_program,
        native_plan->linear_aggregate_specs.size());
    D_ASSERT(state.linear_aggregate_results.size() == chunk.ColumnCount());
    D_ASSERT(native_plan->types.size() == chunk.ColumnCount());
    chunk.SetCardinality(1);
    for (idx_t output_index = 0; output_index < chunk.ColumnCount(); output_index++) {
        chunk.SetValue(output_index, 0,
                       LinearAggregateResultValue(
                           native_plan->types[output_index],
                           state.linear_aggregate_results[output_index]));
    }
    return SourceResultType::FINISHED;
}

SourceResultType ExecutePersistentJoinUngroupedPath(
    ExecutionContext &context, DataChunk &chunk,
    const NativePlan *native_plan, TqexExecutionSourceState &state) {
    D_ASSERT(native_plan->join);
    D_ASSERT(native_plan->aggregate_backend);
    auto append_sources = [](vector<idx_t> &destination,
                             const vector<idx_t> &sources) {
        for (auto source : sources) {
            if (std::find(destination.begin(), destination.end(), source) ==
                destination.end()) {
                destination.push_back(source);
            }
        }
    };
    auto slots_for_sources = [](const vector<int32_t> &resident_slots,
                                const vector<idx_t> &sources,
                                const char *label) {
        vector<int32_t> slots;
        slots.reserve(sources.size());
        for (auto source : sources) {
            if (source >= resident_slots.size() ||
                resident_slots[source] < 0) {
                throw InternalException(
                    "persistent native join %s source is not resident",
                    label);
            }
            slots.push_back(resident_slots[source]);
        }
        return slots;
    };

    auto consume_joined_batch = [&](tqex_batch_state *joined_batch) {
        if (!joined_batch) {
            throw InternalException(
                "persistent native joined aggregate batch is unavailable");
        }
        vector<int32_t> predicate_slots;
        predicate_slots.reserve(
            native_plan->joined_string_bools.size() +
            native_plan->joined_expression_outputs.size());
        for (idx_t predicate_index = 0;
             predicate_index < native_plan->joined_string_bools.size();
             ++predicate_index) {
            const auto joined_input =
                native_plan->joined_string_bools[predicate_index]
                    .joined_input_index;
            predicate_slots.push_back(
                native_plan->aggregate_backend
                    ->ApplyStringFilterAppendBool(
                        *state.joined_string_bool_programs
                             [predicate_index],
                        joined_batch,
                        NumericCast<int32_t>(joined_input)));
        }

        if (native_plan->joined_expression_program) {
            vector<int32_t> expression_input_slots;
            expression_input_slots.reserve(
                native_plan->joined_expression_value_inputs.size() +
                native_plan->joined_expression_bool_inputs.size());
            for (auto joined_input :
                 native_plan->joined_expression_value_inputs) {
                expression_input_slots.push_back(
                    NumericCast<int32_t>(joined_input));
            }
            for (auto bool_input :
                 native_plan->joined_expression_bool_inputs) {
                if (bool_input >= predicate_slots.size()) {
                    throw InternalException(
                        "persistent native joined expression references an invalid string predicate");
                }
                expression_input_slots.push_back(
                    predicate_slots[bool_input]);
            }
            auto expression_outputs =
                native_plan->aggregate_backend->ApplyExpression(
                    *native_plan->joined_expression_program,
                    joined_batch, expression_input_slots,
                    native_plan->joined_expression_outputs.size());
            predicate_slots.insert(predicate_slots.end(),
                                   expression_outputs.begin(),
                                   expression_outputs.end());
        }

        for (idx_t aggregate_index = 0;
             aggregate_index <
                 native_plan->joined_decimal_aggregates.size();
             ++aggregate_index) {
            const auto &aggregate =
                native_plan->joined_decimal_aggregates[aggregate_index];
            int32_t predicate_slot = -1;
            if (aggregate.predicate_bool_index >= 0) {
                const auto predicate_index = NumericCast<idx_t>(
                    aggregate.predicate_bool_index);
                if (predicate_index >= predicate_slots.size()) {
                    throw InternalException(
                        "persistent native decimal aggregate predicate is unavailable");
                }
                predicate_slot = predicate_slots[predicate_index];
            }
            native_plan->aggregate_backend
                ->UpdateDecimalAffineProductSumFromBatch(
                    *state.joined_decimal_programs[aggregate_index],
                    joined_batch,
                    NumericCast<int32_t>(aggregate.lhs_input_index),
                    NumericCast<int32_t>(aggregate.rhs_input_index),
                    predicate_slot);
        }
    };

    auto consume_cached_joined_batch =
        [&](CachedJoinedAggregateBatch &cached) {
            native_plan->aggregate_backend->TruncateBatchColumns(
                cached.batch, cached.raw_column_count);
            try {
                consume_joined_batch(cached.batch);
            } catch (...) {
                native_plan->aggregate_backend->TruncateBatchColumns(
                    cached.batch, cached.raw_column_count);
                throw;
            }
            native_plan->aggregate_backend->TruncateBatchColumns(
                cached.batch, cached.raw_column_count);
        };

    if (state.joined_cache_hit) {
        D_ASSERT(state.joined_cache_entry);
        for (auto &cached : state.joined_cache_entry->batches) {
            consume_cached_joined_batch(cached);
        }
    } else {
        D_ASSERT(state.joined_persistent_hash_program);

    vector<idx_t> build_sources;
    append_sources(build_sources,
                   native_plan->join->build_key_sources);
    append_sources(build_sources,
                   native_plan->join->build_payload_sources);
    auto &build_scan = *native_plan->join->build_scan;
    auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
    NativeJoinMorsel build_morsel(
        build_scan, build_sources, NATIVE_SCAN_MORSEL_ROWS);
    int64_t scanned_build_rows = 0;
    idx_t build_max_string_byte_length = 0;
    auto update_build_morsel = [&](NativeJoinMorsel &morsel) {
        if (morsel.Empty()) {
            return;
        }
        NativeBatchGuard build_batch(native_plan->aggregate_backend,
                                     morsel.RowCount());
        const auto build_slots = morsel.PopulateBatch(
            build_batch.Get(), native_plan->aggregate_backend);
        const auto key_slots = slots_for_sources(
            build_slots, native_plan->join->build_key_sources,
            "build key");
        const auto payload_slots = slots_for_sources(
            build_slots, native_plan->join->build_payload_sources,
            "build payload");
        native_plan->aggregate_backend->BuildUpdatePersistentHashJoin(
            *state.joined_persistent_hash_program, build_batch.Get(),
            key_slots, payload_slots);
        for (auto source :
             native_plan->join->build_payload_sources) {
            build_max_string_byte_length = std::max<idx_t>(
                build_max_string_byte_length,
                morsel.MaximumStringByteLength(source));
        }
        morsel.Reset();
    };
    DataChunk build_chunk;
    build_chunk.Initialize(context.client, build_scan.output_types);
    while (true) {
        build_chunk.Reset();
        TableFunctionInput function_input(
            build_scan.bind_data.get(), build_runtime.local_state.get(),
            build_runtime.global_state.get());
        build_scan.function.function(context.client, function_input,
                                     build_chunk);
        if (build_chunk.size() == 0) {
            break;
        }
        if (scanned_build_rows > native_plan->join->max_build_rows -
                                     NumericCast<int64_t>(build_chunk.size())) {
            throw OutOfMemoryException(
                "persistent native join build exceeds the %lld-row safety cap",
                native_plan->join->max_build_rows);
        }
        if (build_morsel.WouldExceedStringBudget(build_chunk)) {
            update_build_morsel(build_morsel);
        }
        build_morsel.Append(build_chunk);
        scanned_build_rows += NumericCast<int64_t>(build_chunk.size());
        if (build_morsel.Full()) {
            update_build_morsel(build_morsel);
        }
    }
    update_build_morsel(build_morsel);

    if (scanned_build_rows > 0) {
        native_plan->aggregate_backend->FinalizePersistentHashJoinBuild(
            *state.joined_persistent_hash_program);
        state.joined_persistent_build_rows =
            native_plan->aggregate_backend->PersistentHashJoinBuildRowCount(
                *state.joined_persistent_hash_program);
        state.joined_persistent_build_capacity =
            native_plan->aggregate_backend
                ->PersistentHashJoinAllocatedBuildCapacity(
                    *state.joined_persistent_hash_program);
        state.joined_persistent_index_runs =
            native_plan->aggregate_backend->PersistentHashJoinIndexRunCount(
                *state.joined_persistent_hash_program);
        if (state.joined_persistent_build_rows != scanned_build_rows ||
            state.joined_persistent_build_capacity <
                state.joined_persistent_build_rows ||
            state.joined_persistent_build_capacity >
                native_plan->join->max_build_rows ||
            state.joined_persistent_index_runs <= 0) {
            throw InternalException(
                "persistent native join build counters violate the bounded state contract");
        }

        vector<idx_t> probe_sources;
        append_sources(probe_sources,
                       native_plan->join->probe_key_sources);
        append_sources(probe_sources,
                       native_plan->join->probe_payload_sources);
        append_sources(probe_sources,
                       native_plan->filter_input_indices);
        idx_t probe_max_string_byte_length = 0;
        auto process_probe_morsel = [&](NativeJoinMorsel &morsel) {
            if (morsel.Empty()) {
                return;
            }
            for (auto source :
                 native_plan->join->probe_payload_sources) {
                probe_max_string_byte_length = std::max<idx_t>(
                    probe_max_string_byte_length,
                    morsel.MaximumStringByteLength(source));
            }
            NativeBatchGuard probe_batch(native_plan->aggregate_backend,
                                         morsel.RowCount());
            auto probe_slots = morsel.PopulateBatch(
                probe_batch.Get(), native_plan->aggregate_backend);
            ApplyPreparedScalarPrograms(
                *native_plan, state, probe_batch.Get(),
                probe_slots);
            const auto key_slots = slots_for_sources(
                probe_slots, native_plan->join->probe_key_sources,
                "probe key");
            const auto payload_slots = slots_for_sources(
                probe_slots, native_plan->join->probe_payload_sources,
                "probe payload");
            auto probe_result = native_plan->aggregate_backend
                                    ->ProbePersistentHashJoinBatchProject(
                                        *state.joined_persistent_hash_program,
                                        probe_batch.Get(), key_slots,
                                        payload_slots);
            NativeBatchOwnership joined_batch;
            joined_batch.backend = native_plan->aggregate_backend;
            joined_batch.batch = probe_result.batch;
            state.joined_persistent_probe_rows +=
                NumericCast<int64_t>(morsel.RowCount());
            state.joined_persistent_output_rows +=
                probe_result.counters.output_count;
            const auto joined_raw_columns = NumericCast<int32_t>(
                native_plan->join->probe_payload_sources.size() +
                native_plan->join->build_payload_sources.size());
            const auto output_rows = NumericCast<idx_t>(
                probe_result.counters.output_count);
            // Every joined payload column owns a value/offset carrier,
            // a validity byte, and at most one maximum-length string.
            // Keep the estimate conservative for both VARCHAR sides.
            const auto payload_columns =
                native_plan->join->probe_payload_sources.size() +
                native_plan->join->build_payload_sources.size();
            const auto bytes_per_row =
                payload_columns * (sizeof(int64_t) + 1) +
                build_max_string_byte_length +
                probe_max_string_byte_length;
            idx_t cache_bytes = 0;
            if (bytes_per_row > 0 &&
                output_rows >
                    (NativeResidentCacheBytes() - 8) /
                        bytes_per_row) {
                cache_bytes = NativeResidentCacheBytes() + 1;
            } else {
                cache_bytes = 8 + output_rows * bytes_per_row;
            }
            if (state.AdoptJoinedAggregateBatch(
                    joined_batch.batch, joined_raw_columns,
                    cache_bytes)) {
                joined_batch.batch = nullptr;
                consume_cached_joined_batch(
                    state.joined_cache_entry->batches.back());
            } else {
                consume_joined_batch(joined_batch.batch);
            }
            morsel.Reset();
        };

        auto &probe_scan = *native_plan->join->probe_scan;
        auto probe_runtime = CreateNativeScanRuntimeState(context,
                                                          probe_scan);
        NativeJoinMorsel probe_morsel(
            probe_scan, probe_sources, NATIVE_SCAN_MORSEL_ROWS);
        DataChunk probe_chunk;
        probe_chunk.Initialize(context.client,
                               probe_scan.output_types);
        while (true) {
            probe_chunk.Reset();
            TableFunctionInput function_input(
                probe_scan.bind_data.get(),
                probe_runtime.local_state.get(),
                probe_runtime.global_state.get());
            probe_scan.function.function(context.client,
                                         function_input, probe_chunk);
            if (probe_chunk.size() == 0) {
                break;
            }
            if (probe_morsel.WouldExceedStringBudget(probe_chunk)) {
                process_probe_morsel(probe_morsel);
            }
            probe_morsel.Append(probe_chunk);
            if (probe_morsel.Full()) {
                process_probe_morsel(probe_morsel);
            }
        }
        process_probe_morsel(probe_morsel);
    }
    state.CompleteJoinedAggregateCacheBuild();
    }

    for (idx_t aggregate_index = 0;
         aggregate_index < state.joined_decimal_programs.size();
         ++aggregate_index) {
        state.joined_decimal_results[aggregate_index] =
            native_plan->aggregate_backend
                ->FinalizeDecimalAffineProductSum(
                    *state.joined_decimal_programs[aggregate_index]);
    }
    chunk.SetCardinality(1);
    if (!native_plan->post_aggregate_ratios.empty()) {
        if (native_plan->post_aggregate_ratios.size() !=
                chunk.ColumnCount() ||
            native_plan->types.size() != chunk.ColumnCount()) {
            throw InternalException(
                "persistent native decimal join ratio output arity differs from the physical output");
        }
        for (idx_t output_index = 0;
             output_index < native_plan->post_aggregate_ratios.size();
             ++output_index) {
            chunk.SetValue(
                output_index, 0,
                PostAggregateRatioValue(
                    native_plan->post_aggregate_ratios[output_index],
                    state.joined_decimal_results));
        }
    } else {
        if (chunk.ColumnCount() != 1 ||
            native_plan->types.size() != 1 ||
            state.joined_decimal_results.size() != 1) {
            throw InternalException(
                "persistent native decimal join aggregate requires one output");
        }
        chunk.SetValue(
            0, 0,
            DecimalAffineResultValue(
                native_plan->types[0],
                state.joined_decimal_results[0]));
    }
    return SourceResultType::FINISHED;
}

SourceResultType ExecuteJoinUngroupedAggregatePath(
    ExecutionContext &context, DataChunk &chunk,
    const NativePlan *native_plan, TqexExecutionSourceState &state) {
    D_ASSERT(native_plan->join);
    D_ASSERT(native_plan->aggregate_backend);
    auto append_sources = [](vector<idx_t> &destination,
                             const vector<idx_t> &sources) {
        for (auto source : sources) {
            if (std::find(destination.begin(), destination.end(), source) ==
                destination.end()) {
                destination.push_back(source);
            }
        }
    };
    auto slots_for_sources = [](const vector<int32_t> &resident_slots,
                                const vector<idx_t> &sources,
                                const char *label) {
        vector<int32_t> slots;
        slots.reserve(sources.size());
        for (auto source : sources) {
            if (source >= resident_slots.size() || resident_slots[source] < 0) {
                throw InternalException("native join aggregate %s source is not resident", label);
            }
            slots.push_back(resident_slots[source]);
        }
        return slots;
    };

    vector<idx_t> build_sources;
    append_sources(build_sources, native_plan->join->build_key_sources);
    append_sources(build_sources, native_plan->join->build_payload_sources);
    auto &build_scan = *native_plan->join->build_scan;
    auto build_runtime = CreateNativeScanRuntimeState(context, build_scan);
    NativeJoinMorsel build_morsel(build_scan, build_sources,
                                  NATIVE_JOIN_BUILD_MAX_ROWS);
    DataChunk build_chunk;
    build_chunk.Initialize(context.client, build_scan.output_types);
    while (true) {
        build_chunk.Reset();
        TableFunctionInput function_input(build_scan.bind_data.get(),
                                          build_runtime.local_state.get(),
                                          build_runtime.global_state.get());
        build_scan.function.function(context.client, function_input, build_chunk);
        if (build_chunk.size() == 0) {
            break;
        }
        if (build_morsel.RowCount() > NATIVE_JOIN_BUILD_MAX_ROWS - build_chunk.size()) {
            throw OutOfMemoryException(
                "native join aggregate build side exceeds the %llu-row safety cap",
                NATIVE_JOIN_BUILD_MAX_ROWS);
        }
        if (build_morsel.WouldExceedStringBudget(build_chunk) &&
            !build_morsel.Empty()) {
            throw OutOfMemoryException(
                "native join aggregate build side exceeds the %llu-byte string safety cap",
                NATIVE_STRING_MORSEL_BYTES);
        }
        build_morsel.Append(build_chunk);
    }
    if (!build_morsel.Empty()) {
        NativeBatchGuard build_batch(native_plan->aggregate_backend,
                                     build_morsel.RowCount());
        state.joined_build_slots = build_morsel.PopulateBatch(
            build_batch.Get(), native_plan->aggregate_backend);
        state.joined_build_batch = build_batch.Release();
    }

    vector<idx_t> probe_sources;
    append_sources(probe_sources, native_plan->join->probe_key_sources);
    append_sources(probe_sources, native_plan->join->probe_payload_sources);
    append_sources(probe_sources, native_plan->filter_input_indices);
    auto process_probe_morsel = [&](NativeJoinMorsel &probe_morsel) {
        if (probe_morsel.Empty() || !state.joined_build_batch) {
            probe_morsel.Reset();
            return;
        }
        NativeBatchGuard probe_batch(native_plan->aggregate_backend,
                                     probe_morsel.RowCount());
        auto probe_resident_slots = probe_morsel.PopulateBatch(
            probe_batch.Get(), native_plan->aggregate_backend);
        ApplyPreparedScalarPrograms(
            *native_plan, state, probe_batch.Get(),
            probe_resident_slots);
        const auto build_key_slots = slots_for_sources(
            state.joined_build_slots, native_plan->join->build_key_sources,
            "build key");
        const auto build_payload_slots = slots_for_sources(
            state.joined_build_slots, native_plan->join->build_payload_sources,
            "build payload");
        const auto probe_key_slots = slots_for_sources(
            probe_resident_slots, native_plan->join->probe_key_sources,
            "probe key");
        const auto probe_payload_slots = slots_for_sources(
            probe_resident_slots, native_plan->join->probe_payload_sources,
            "probe payload");
        NativeBatchOwnership joined_batch;
        joined_batch.backend = native_plan->aggregate_backend;
        joined_batch.batch = native_plan->aggregate_backend->ExecuteHashJoinBatchProject(
            state.joined_build_batch, build_key_slots, build_payload_slots,
            probe_batch.Get(), probe_key_slots, probe_payload_slots);

        vector<int32_t> predicate_slots;
        predicate_slots.reserve(native_plan->joined_string_bools.size());
        for (idx_t predicate_index = 0;
             predicate_index < native_plan->joined_string_bools.size();
             predicate_index++) {
            const auto joined_input =
                native_plan->joined_string_bools[predicate_index].joined_input_index;
            predicate_slots.push_back(
                native_plan->aggregate_backend->ApplyStringFilterAppendBool(
                    *state.joined_string_bool_programs[predicate_index],
                    joined_batch.batch, NumericCast<int32_t>(joined_input)));
        }
        for (idx_t aggregate_index = 0;
             aggregate_index < native_plan->joined_decimal_aggregates.size();
             aggregate_index++) {
            const auto &aggregate =
                native_plan->joined_decimal_aggregates[aggregate_index];
            int32_t predicate_slot = -1;
            if (aggregate.predicate_bool_index >= 0) {
                const auto predicate_index =
                    NumericCast<idx_t>(aggregate.predicate_bool_index);
                if (predicate_index >= predicate_slots.size()) {
                    throw InternalException(
                        "native join aggregate predicate slot is out of range");
                }
                predicate_slot = predicate_slots[predicate_index];
            }
            native_plan->aggregate_backend->UpdateDecimalAffineProductSumFromBatch(
                *state.joined_decimal_programs[aggregate_index], joined_batch.batch,
                NumericCast<int32_t>(aggregate.lhs_input_index),
                NumericCast<int32_t>(aggregate.rhs_input_index), predicate_slot);
        }
        probe_morsel.Reset();
    };

    if (state.joined_build_batch) {
        auto &probe_scan = *native_plan->join->probe_scan;
        auto probe_runtime = CreateNativeScanRuntimeState(context, probe_scan);
        NativeJoinMorsel probe_morsel(probe_scan, probe_sources,
                                      NATIVE_SCAN_MORSEL_ROWS);
        DataChunk probe_chunk;
        probe_chunk.Initialize(context.client, probe_scan.output_types);
        while (true) {
            probe_chunk.Reset();
            TableFunctionInput function_input(probe_scan.bind_data.get(),
                                              probe_runtime.local_state.get(),
                                              probe_runtime.global_state.get());
            probe_scan.function.function(context.client, function_input, probe_chunk);
            if (probe_chunk.size() == 0) {
                break;
            }
            if (probe_morsel.WouldExceedStringBudget(probe_chunk)) {
                process_probe_morsel(probe_morsel);
            }
            probe_morsel.Append(probe_chunk);
            if (probe_morsel.Full()) {
                process_probe_morsel(probe_morsel);
            }
        }
        process_probe_morsel(probe_morsel);
    }

    for (idx_t aggregate_index = 0;
         aggregate_index < state.joined_decimal_programs.size(); aggregate_index++) {
        state.joined_decimal_results[aggregate_index] =
            native_plan->aggregate_backend->FinalizeDecimalAffineProductSum(
                *state.joined_decimal_programs[aggregate_index]);
    }
    if (native_plan->post_aggregate_ratios.size() != chunk.ColumnCount()) {
        throw InternalException(
            "native join aggregate ratio output arity differs from the physical output");
    }
    chunk.SetCardinality(1);
    for (idx_t output_index = 0;
         output_index < native_plan->post_aggregate_ratios.size(); output_index++) {
        chunk.SetValue(output_index, 0,
                       PostAggregateRatioValue(
                           native_plan->post_aggregate_ratios[output_index],
                           state.joined_decimal_results));
    }
    return SourceResultType::FINISHED;
}

} // namespace

SourceResultType ExecuteNativeReadData(ExecutionContext &context, DataChunk &chunk,
                                       OperatorSourceInput &input,
                                       const NativePlan *native_plan,
                                       const shared_ptr<TqexClientContextState> &hook_state) {
    auto &state = input.global_state.Cast<TqexExecutionSourceState>();
    try {
        if (native_plan->cpu_small_tzdb_eligible) {
            SourceResultType cpu_res = SourceResultType::FINISHED;
            if (!TryExecuteSmallTzdbOnCpu(context, *native_plan, chunk, state, cpu_res)) {
                throw InternalException("compressed-domain CPU .tzdb execution failed");
            }
            return cpu_res;
        }
        if (native_plan->kind == NativePlanKind::STAGE_GRAPH &&
            native_plan->stage_graph &&
            native_plan->stage_graph->Budget().max_final_rows >
                STANDARD_VECTOR_SIZE) {
            if (!state.stage_materialized) {
                ExecuteNativeStageGraph(context, chunk, *native_plan,
                                        &state.stage_output_columns, &state);
                state.stage_materialized = true;
                state.stage_output_offset = 0;
            }
            const auto total = state.stage_output_columns.empty()
                                   ? idx_t(0)
                                   : state.stage_output_columns[0].size();
            if (state.stage_output_offset >= total) {
                return SourceResultType::FINISHED;
            }
            if (state.stage_output_columns.size() != chunk.ColumnCount()) {
                throw InternalException(
                    "native paginated stage output arity differs");
            }
            const auto count = std::min<idx_t>(
                STANDARD_VECTOR_SIZE, total - state.stage_output_offset);
            chunk.SetCardinality(count);
            for (idx_t column = 0; column < chunk.ColumnCount(); ++column) {
                if (state.stage_output_columns[column].size() != total) {
                    throw InternalException(
                        "native paginated stage columns have inconsistent lengths");
                }
                for (idx_t row = 0; row < count; ++row) {
                    chunk.SetValue(
                        column, row,
                        state.stage_output_columns[column]
                                                  [state.stage_output_offset + row]);
                }
            }
            state.stage_output_offset += count;
            return state.stage_output_offset >= total
                       ? SourceResultType::FINISHED
                       : SourceResultType::HAVE_MORE_OUTPUT;
        }
        if (native_plan->kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
            native_plan->kind != NativePlanKind::FILTERED_SCAN) {
            if (state.emitted) {
                return SourceResultType::FINISHED;
            }
            state.emitted = true;
        }
        if (native_plan->kind == NativePlanKind::EMPTY_RESULT) {
            return SourceResultType::FINISHED;
        }
        if (native_plan->kind == NativePlanKind::STAGE_GRAPH) {
            return ExecuteNativeStageGraph(context, chunk, *native_plan,
                                           nullptr, &state);
        }
        if (native_plan->kind == NativePlanKind::FILTERED_SCAN) {
            return ExecuteFilteredScanPath(context, chunk, input, native_plan, state, hook_state);
        }
        if (native_plan->kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN) {
            return ExecuteUngroupedAggregateScanPath(context, chunk, input, native_plan, state, hook_state);
        }
        if (native_plan->kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
            return ExecuteLinearAggregateScanPath(context, chunk, input, native_plan, state, hook_state);
        }
        if (native_plan->kind == NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
            return ExecutePersistentJoinUngroupedPath(context, chunk, native_plan, state);
        }
        if (native_plan->kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE) {
            return ExecuteJoinUngroupedAggregatePath(context, chunk, native_plan, state);
        }
        if (native_plan->kind == NativePlanKind::ORDERED_FILTERED_SCAN) {
            return ExecuteOrderedFilteredScanPath(context, chunk, input, native_plan, state, hook_state);
        }
        if (native_plan->kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
            return ExecuteGroupedAggregateScanPath(context, chunk, input, native_plan, state, hook_state);
        }
        D_ASSERT(native_plan->kind == NativePlanKind::CONSTANT_ROW);
        D_ASSERT(native_plan->values.size() == chunk.ColumnCount());
        chunk.SetCardinality(1);
        for (idx_t column = 0; column < native_plan->values.size(); column++) {
            chunk.SetValue(column, 0, native_plan->values[column]);
        }
        return SourceResultType::FINISHED;
    } catch (const std::exception &exception) {
        hook_state->RecordNativeError(exception.what());
        throw;
    } catch (...) {
        hook_state->RecordNativeError("unknown native query execution error");
        throw;
    }
}

} // namespace exec_detail
} // namespace tqex
} // namespace duckdb
