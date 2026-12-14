// SPDX-License-Identifier: Apache-2.0
// Core execution runtime state, lifecycle, and frozen shared helpers.
#include "runtime/exec_internal.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_table_function.hpp"

namespace duckdb {
namespace tqex {
namespace exec_detail {

int64_t NativeEnvPositiveInt64(const char *name, int64_t fallback,
                               int64_t maximum) {
    const auto *raw = std::getenv(name);
    if (!raw || !*raw) {
        return fallback;
    }
    char *end = nullptr;
    errno = 0;
    const auto parsed = std::strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || parsed <= 0) {
        return fallback;
    }
    return std::min<int64_t>(parsed, maximum);
}

int64_t NativeVarcharDictionaryMaxRows() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_MAX_ROWS", 268435456, 268435456);
    return value;
}

int64_t NativeVarcharDictionaryMaxStringBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_MAX_STRING_BYTES",
        40LL * 1024LL * 1024LL * 1024LL, 64LL * 1024LL * 1024LL * 1024LL);
    return value;
}

idx_t NativeVarcharDictionaryReservationBytes() {
    static const auto value = static_cast<idx_t>(NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_RESERVATION_BYTES",
        40LL * 1024LL * 1024LL * 1024LL, 64LL * 1024LL * 1024LL * 1024LL));
    return value;
}

idx_t NativeVarcharDictionaryResidentCapBytes() {
    static const auto value = static_cast<idx_t>(NativeEnvPositiveInt64(
        "TQEX_VARCHAR_DICTIONARY_RESIDENT_CAP_BYTES",
        48LL * 1024LL * 1024LL * 1024LL, 64LL * 1024LL * 1024LL * 1024LL));
    return value;
}

idx_t NativeResidentCacheBytes() {
    static const auto value = static_cast<idx_t>(NativeEnvPositiveInt64(
        "TQEX_NATIVE_RESIDENT_CACHE_BYTES",
        64LL * 1024LL * 1024LL * 1024LL,
        64LL * 1024LL * 1024LL * 1024LL));
    return value;
}

int64_t NativeVarcharPredicateLutCacheBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_PREDICATE_LUT_CACHE_BYTES", 64LL * 1024LL * 1024LL,
        8LL * 1024LL * 1024LL * 1024LL);
    return value;
}

int64_t NativeVarcharTransformLutCacheBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_VARCHAR_TRANSFORM_LUT_CACHE_BYTES", 64LL * 1024LL * 1024LL,
        8LL * 1024LL * 1024LL * 1024LL);
    return value;
}

int64_t NativeStringCaseDictionaryResultBytes() {
    static const auto value = NativeEnvPositiveInt64(
        "TQEX_STRING_CASE_DICTIONARY_RESULT_BYTES", 1024LL * 1024LL * 1024LL,
        16LL * 1024LL * 1024LL * 1024LL);
    return value;
}

int32_t SortScalarTypeForLogical(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return TQEX_SORT_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::DECIMAL:
        return TQEX_SORT_SCALAR_INT64;
    case LogicalTypeId::FLOAT:
        return TQEX_SORT_SCALAR_FLOAT32;
    case LogicalTypeId::DOUBLE:
        return TQEX_SORT_SCALAR_FLOAT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_SORT_SCALAR_STRING;
    default:
        throw InternalException("unsupported ordered scan sort key type");
    }
}

idx_t GroupedScanTargetRows(const NativePlan &plan) {
    // The 64 MiB string-byte guard below already bounds a morsel, so a fixed
    // 64K-row cap only multiplies launch and merge overhead. Let larger row
    // targets reach the byte guard, which flushes earlier for wide string
    // payloads and keeps grouping work amortized for short variable-length
    // string columns.
    if (plan.requires_group_key_encoding) {
        if (!plan.grouped_keys.empty()) {
            for (auto &key : plan.grouped_keys) {
                if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
                    return NATIVE_STAGE_SCAN_MORSEL_ROWS;
                }
            }
        } else if (plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            return NATIVE_STAGE_SCAN_MORSEL_ROWS;
        }
        // Numeric group discovery merges each morsel's new codes into the
        // persistent sorted domain. A larger morsel cuts the number of merges
        // (and the total elements copied through the merge) without growing
        // the per-morsel payload beyond the numeric key and aggregate state.
        // High-cardinality 64-bit integer grouping motivates this sizing:
        // smaller morsels re-copied a growing 100M-element domain dozens of
        // times.
        return NATIVE_GROUPED_NUMERIC_MORSEL_ROWS;
    }
    return NATIVE_SCAN_MORSEL_ROWS;
}

idx_t ResidentUngroupedScanTargetRows(const NativePlan &plan) {
    if (CanUseFilteredResidentCache(plan)) {
        // Admission is bounded to one numeric morsel, including projections
        // that are not predicate inputs. Adoption accounts for host and GPU.
        return NATIVE_SCAN_MORSEL_ROWS;
    }
    if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN &&
        PlanRequiresStringColumns(plan)) {
        // Ordered VARCHAR plans retain only a bounded result window. Let the
        // existing 64 MiB string-byte guard decide whether a 2M-row morsel is
        // admissible instead of forcing sixteen 64K sorts on a 1M-row table.
        return NATIVE_ORDERED_STRING_MORSEL_ROWS;
    }
    if (!IsUngroupedResidentCacheShape(plan) ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        PlanRequiresStringColumns(plan)) {
        // String columns are bounded by WouldExceedStringBudget(), which
        // flushes on the actual UTF8 byte volume. Returning a fixed 64K-row
        // target here forced thousands of tiny native string-distinct and
        // transform batches for a 100M-row scan; the byte guard already
        // protects memory, so keep the regular morsel row target.
        return NATIVE_SCAN_MORSEL_ROWS;
    }

    vector<int32_t> scalar_types(plan.scan->output_types.size(), -1);
    for (const auto &aggregate : plan.aggregates) {
        if (aggregate.backend_spec.input_index >= 0) {
            scalar_types[NumericCast<idx_t>(
                aggregate.backend_spec.input_index)] =
                aggregate.string_distinct
                    ? TQEX_BATCH_SCALAR_STRING
                    : aggregate.backend_spec.scalar_type;
        }
        if (aggregate.decimal_rhs_input_index >= 0) {
            scalar_types[NumericCast<idx_t>(
                aggregate.decimal_rhs_input_index)] =
                TQEX_BATCH_SCALAR_INT64;
        }
    }
    for (idx_t input = 0; input < plan.filter_input_indices.size(); input++) {
        scalar_types[plan.filter_input_indices[input]] =
            plan.filter_input_scalar_types[input];
    }

    uint64_t resident_bytes_per_row = 1; // NativeBatch selection.
    for (auto scalar_type : scalar_types) {
        if (scalar_type < 0) {
            continue;
        }
        switch (scalar_type) {
        case TQEX_BATCH_SCALAR_INT32:
        case TQEX_BATCH_SCALAR_FLOAT32:
            resident_bytes_per_row += sizeof(int32_t);
            break;
        case TQEX_BATCH_SCALAR_INT64:
        case TQEX_BATCH_SCALAR_FLOAT64:
            resident_bytes_per_row += sizeof(int64_t);
            break;
        default:
            return NATIVE_SCAN_MORSEL_ROWS;
        }
        resident_bytes_per_row += 1; // Dense validity tensor.
    }

    // Eager ATen retains one boolean result per numeric filter clause. The
    // decimal update additionally materializes selection/validity masks,
    // selected operands, validation temporaries, affine RHS, product, and a
    // reduction workspace. Keep a conservative fixed allowance while still
    // letting resident numeric scans amortize launch overhead.
    const uint64_t filter_workspace_per_row = plan.filter_clauses.size() + 1;
    constexpr uint64_t DECIMAL_WORKSPACE_BYTES_PER_ROW = 128;
    const uint64_t live_bytes_per_row = resident_bytes_per_row +
                                        filter_workspace_per_row +
                                        DECIMAL_WORKSPACE_BYTES_PER_ROW;
    constexpr uint64_t ADAPTIVE_WORKING_SET_BYTES =
        2ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr idx_t MAX_RESIDENT_DECIMAL_MORSEL_ROWS = 16ULL * 1024ULL * 1024ULL;
    const auto budget_rows = NumericCast<idx_t>(
        ADAPTIVE_WORKING_SET_BYTES / std::max<uint64_t>(live_bytes_per_row, 1));
    return std::max<idx_t>(
        NATIVE_SCAN_MORSEL_ROWS,
        std::min<idx_t>(budget_rows, MAX_RESIDENT_DECIMAL_MORSEL_ROWS));
}

bool TryMapBatchScalarType(const LogicalType &type, int32_t &scalar_type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        scalar_type = TQEX_BATCH_SCALAR_INT32;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        scalar_type = TQEX_BATCH_SCALAR_INT64;
        return true;
    case LogicalTypeId::FLOAT:
        scalar_type = TQEX_BATCH_SCALAR_FLOAT32;
        return true;
    case LogicalTypeId::DOUBLE:
        scalar_type = TQEX_BATCH_SCALAR_FLOAT64;
        return true;
    case LogicalTypeId::VARCHAR:
        scalar_type = TQEX_BATCH_SCALAR_STRING;
        return true;
    default:
        return false;
    }
}

int32_t BatchScalarTypeForLogical(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
        return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return TQEX_BATCH_SCALAR_INT64;
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() == PhysicalType::INT32) {
            return TQEX_BATCH_SCALAR_INT32;
        }
        if (type.InternalType() == PhysicalType::INT64) {
            return TQEX_BATCH_SCALAR_INT64;
        }
        throw InternalException(
            "native batch DECIMAL carrier must be INT32 or INT64");
    case LogicalTypeId::FLOAT:
        return TQEX_BATCH_SCALAR_FLOAT32;
    case LogicalTypeId::DOUBLE:
        return TQEX_BATCH_SCALAR_FLOAT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_BATCH_SCALAR_STRING;
    default:
        throw InternalException("unsupported native batch logical type");
    }
}

StorageIndex TransformLateFetchStorageIndex(const ColumnIndex &column_id) {
    vector<StorageIndex> children;
    children.reserve(column_id.ChildIndexCount());
    for (auto &child : column_id.GetChildIndexes()) {
        children.push_back(TransformLateFetchStorageIndex(child));
    }
    return StorageIndex(column_id.GetPrimaryIndex(), std::move(children));
}

TqexExecutionSourceState::TqexExecutionSourceState(ClientContext &context, const NativePlan &plan,
 const shared_ptr<TqexClientContextState> &hook_state)
 : emitted(false), aggregate_backend(plan.aggregate_backend), aggregate_state(nullptr) {
    NativePhaseScope phase_scope("init");
    hook_state_ref = hook_state;
    ValidateGroupedAffineOutputRanges(context, plan);
    if (plan.cpu_small_tzdb_eligible) {
        ResetStorageStats();
        hook_state->RecordNativeQueryExecution(plan.kind);
        return;
    }
    grouped_topn_pipeline_qualification =
        QualifyGroupedTopNPipeline(context, plan);
    numeric_pair_count_window_qualification =
        QualifyNumericPairCountWindow(context, plan);
    multi_key_count_once_qualification =
        QualifyMultiKeyCountOnce(context, plan);
    temporal_minute_count_qualification =
        QualifyTemporalMinuteCount(context, plan);
    if (plan.cuda_graph_policy == TqexFusionPolicy::REQUIRED &&
        !grouped_topn_pipeline_qualification.eligible) {
        throw InvalidInputException(
            "required grouped Top-N CUDA Graph is unavailable: " +
            grouped_topn_pipeline_qualification.reason);
    }
    varchar_dictionary_ledger =
        hook_state_ref->GetOrCreateResidentCacheLedger();
    ResetStorageStats();
    hook_state->RecordNativeQueryExecution(plan.kind);
    hook_state->RecordCudaGraph(
        plan.cuda_graph_policy,
        plan.cuda_graph_policy != TqexFusionPolicy::OFF &&
            grouped_topn_pipeline_qualification.eligible,
        false, false, 0,
        grouped_topn_pipeline_qualification.reason);
    hook_state->RecordFusionDecision(
        plan.fusion_policy,
        static_cast<bool>(plan.fused_expression_program) ||
            plan.linear_filter_fusion_selected);
    filtered_scan_pruned_empty = FilteredScanCanPruneToEmpty(context, plan);
    fast_min_max_from_storage =
        TryGetUngroupedMinMaxStorageValues(
            context, plan, fast_min_max_values);
    if (!filtered_scan_pruned_empty && !fast_min_max_from_storage) {
        InitializeVarcharDictionaryRequests(context, plan);
    }
    const auto *plan_trace = std::getenv("TQEX_PLAN_TRACE");
    if (plan_trace && std::strcmp(plan_trace, "1") == 0) {
        idx_t stage_filters = 0;
        for (const auto &runtime : plan.stage_scan_runtime_specs) {
            if (runtime.scan && runtime.scan->table_filters) {
                stage_filters += runtime.scan->table_filters->filters.size();
            }
        }
        idx_t join_filters = 0;
        if (plan.join) {
            if (plan.join->build_scan &&
                plan.join->build_scan->table_filters) {
                join_filters +=
                    plan.join->build_scan->table_filters->filters.size();
            }
            if (plan.join->probe_scan &&
                plan.join->probe_scan->table_filters) {
                join_filters +=
                    plan.join->probe_scan->table_filters->filters.size();
            }
        }
        std::fprintf(
            stderr,
            "TQEX_PLAN_TRACE kind=%d pushed_filters=%llu string_filters=%llu "
            "late_materialized=%d ordered_limit=%lld rows=%llu "
            "stage_scans=%llu stage_filters=%llu join_filters=%llu "
            "persistent_topn=%d ordered_outputs=%llu ordered_keys=%llu\n",
            static_cast<int>(plan.kind),
            static_cast<unsigned long long>(
                plan.scan && plan.scan->table_filters
                    ? plan.scan->table_filters->filters.size()
                    : 0),
            static_cast<unsigned long long>(plan.string_filters.size()),
            int(plan.ordered_late_materialized),
            static_cast<long long>(plan.ordered_limit),
            static_cast<unsigned long long>(
                plan.scan && plan.scan->bind_data &&
                        plan.scan->function.name == "seq_scan"
                    ? TqexGetTableTotalRows(
                          plan.scan->bind_data->Cast<TableScanBindData>().table)
                    : 0),
            static_cast<unsigned long long>(
                plan.stage_scan_runtime_specs.size()),
            static_cast<unsigned long long>(stage_filters),
            static_cast<unsigned long long>(join_filters),
            int(plan.ordered_persistent_topn_eligible),
            static_cast<unsigned long long>(
                plan.ordered_output_sources.size()),
            static_cast<unsigned long long>(
                plan.ordered_sort_keys.size()));
    }
    Value execution_cache_setting;
    const bool allow_execution_cache = context.TryGetCurrentSetting("tqex_execution_cache", execution_cache_setting) &&
        !execution_cache_setting.IsNull() && execution_cache_setting.GetValue<bool>();
    const bool ungrouped_cache_eligible = allow_execution_cache &&
        !plan.aggregate_backend.full.valid() &&
        !filtered_scan_pruned_empty && !fast_min_max_from_storage &&
        CanUseUngroupedResidentCache(context, plan);
    const bool resident_dictionary_ready = allow_execution_cache &&
        !plan.aggregate_backend.full.valid() &&
        !filtered_scan_pruned_empty && !fast_min_max_from_storage &&
        CanUseResidentCacheForCurrentDictionaries(plan);
    if (ungrouped_cache_eligible && resident_dictionary_ready) {
        resident_cache_guard =
            unique_lock<mutex>(resident_ungrouped_cache_lock);
        const auto cache_key = UngroupedResidentCacheKey(
            context, plan, varchar_dictionary_requests,
            grouped_topn_pipeline_qualification);
        auto cache_owner = resident_ungrouped_cache
                               ? resident_ungrouped_cache->owner.lock()
                               : nullptr;
        const bool dictionary_ready =
            plan.varchar_dictionary_requests.empty() ||
            varchar_dictionary_hit_mode;
        const bool cache_matches =
            resident_ungrouped_cache &&
            resident_ungrouped_cache->complete && cache_owner &&
            cache_owner.get() == hook_state.get() &&
            resident_ungrouped_cache->key == cache_key &&
            dictionary_ready;
        if (cache_matches) {
            resident_cache_entry = resident_ungrouped_cache;
            resident_cache_hit = true;
            grouped_topn_pipeline_hit =
                plan.cuda_graph_policy != TqexFusionPolicy::OFF &&
                grouped_topn_pipeline_qualification.eligible &&
                static_cast<bool>(
                    resident_cache_entry->grouped_topn_pipeline);
            hook_state_ref->RecordAggregateBatchCache(
                true, resident_cache_entry->byte_size);
            if (grouped_topn_pipeline_hit) {
                const auto &metrics = resident_cache_entry
                                          ->grouped_topn_pipeline_metrics;
                hook_state_ref->RecordCudaGraph(
                    plan.cuda_graph_policy, true, metrics.captured != 0,
                    false,
                    NumericCast<idx_t>(metrics.graph_replay_count),
                    "READY");
            }
        } else {
            DestroyResidentUngroupedCache();
            resident_ungrouped_cache = new ResidentUngroupedCacheEntry(
                cache_key, plan.aggregate_backend, hook_state,
                PinnedVarcharDictionaries());
            resident_cache_entry = resident_ungrouped_cache;
            resident_cache_build = true;
        }
    }
    grouped_window_enabled = resident_cache_hit && resident_cache_entry &&
        resident_cache_entry->batches.size() == 1 &&
        resident_cache_entry->batches[0].dictionary_sidecars_retained &&
        resident_cache_entry->batches[0].row_count <= TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS &&
        TryGetGroupedWindowShape(plan, grouped_window_shape);
    // Prepare/capture and acquire the cache-owned lease before choosing to
    // omit the general grouped state. Failed admission leaves it available.
    grouped_distinct_window_enabled = !grouped_topn_pipeline_hit &&
        resident_cache_hit && resident_cache_entry && resident_cache_entry->complete &&
        resident_cache_entry->batches.size() == 1 &&
        TryPrepareGroupedDistinctWindow(plan, resident_cache_entry->batches[0],
                                        *varchar_dictionary_ledger);
    prepared_count_window_candidate = TryGetPreparedCountWindowShape(plan, prepared_count_window_shape);
    if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled &&
        prepared_count_window_candidate && resident_cache_hit && resident_cache_entry &&
        resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
        auto &cached = resident_cache_entry->batches[0];
        if (plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained) {
            shared_ptr<NativeStringDictionaryProgram> dictionary;
            if (prepared_count_window_shape.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
                const auto *runtime = WarmVarcharDictionaryRequest(
                    NumericCast<idx_t>(prepared_count_window_shape.spec.key_slot));
                if (runtime) dictionary = runtime->handle.Program();
            }
            string reason;
            prepared_count_window_enabled = TryPreparePreparedCountWindow(
                plan, prepared_count_window_shape, cached.batch, cached.resident_slots, cached.row_count,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), dictionary,
                *varchar_dictionary_ledger, cached.prepared_count_window, reason);
        }
    }
    prepared_multi_count_input_candidate = TryGetPreparedMultiCountWindowShape(
        plan, prepared_multi_count_window_shape, false);
    prepared_multi_count_window_candidate = prepared_multi_count_input_candidate &&
        plan.cuda_graph_policy == TqexFusionPolicy::AUTO;
    const bool prepared_multi_filtered_input =
        PlanHasResidentPredicates(plan);
    string prepared_multi_admission_reason;
    if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&
        !plan.grouped_filtered_topn &&
        prepared_multi_count_window_candidate && resident_cache_hit && resident_cache_entry &&
        resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
        auto &cached = resident_cache_entry->batches[0];
        if (plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained) {
            vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_count_window_shape.spec.window.key_count);
            for (idx_t key = 0; key < dictionaries.size(); ++key) {
                const auto &spec = prepared_multi_count_window_shape.spec.window.keys[key];
                if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                    const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                    if (runtime) dictionaries[key] = runtime->handle;
                }
            }
            prepared_multi_count_window_enabled = TryPreparePreparedMultiCountWindow(
                plan, prepared_multi_count_window_shape, cached.batch, cached.resident_slots,
                cached.raw_column_count, cached.row_count,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
                *varchar_dictionary_ledger, cached.prepared_multi_count_window, prepared_multi_admission_reason,
                &resident_cache_entry->pinned_dictionaries, &cached.string_case_category_cache);
        }
    }
    if (!prepared_multi_count_window_enabled &&
        prepared_multi_count_window_candidate &&
        (prepared_multi_filtered_input || plan.grouped_filtered_topn) &&
        resident_cache_hit && resident_cache_entry &&
        resident_cache_entry->complete &&
        resident_cache_entry->batches.size() == 1) {
        auto &cached = resident_cache_entry->batches[0];
        const auto signature = FilteredResidentInputSignature(plan, cached);
        prepared_multi_count_window_enabled = !signature.empty() &&
            cached.filtered_input_signature == signature && cached.filtered_input &&
            cached.filtered_input->prepared_multi_count_window;
    }
    // Optional dense replay input: without it every warm replay re-derives
    // the same literal predicate selection across the whole resident
    // morsel before a replay that only needs the surviving rows.
    // The rejection verdict used to be computed and dropped, which left a
    // failed materialization indistinguishable from an admission refusal.
    // Keep the first failing term of the conjunction so the trace names it.
    // The single COUNT window is admitted second and only when the multi
    // family did not claim this plan, so at most one family owns the dense
    // copy. Its string-predicate policy differs; see the rejection helper.
    const bool dense_count_family = prepared_count_window_enabled;
    const bool dense_multi_family = prepared_multi_count_window_enabled ||
        (prepared_multi_count_window_candidate &&
         (prepared_multi_filtered_input || plan.grouped_filtered_topn));
    const bool dense_family_enabled = dense_count_family || dense_multi_family;
    const char *dense_replay_rejection =
        dense_count_family
            ? FilteredResidentInputRejection(plan, true, false, false, false)
            : dense_multi_family
                  ? FilteredResidentInputRejection(
                        plan, false,
                        prepared_multi_count_window_shape.has_case_key,
                        prepared_multi_count_window_shape.has_key_transforms,
                        prepared_multi_count_window_shape.has_case_key)
                  : "PREPARED_WINDOW_NOT_ENABLED";
    const char *dense_replay_reason =
        !dense_family_enabled ? "PREPARED_WINDOW_NOT_ENABLED"
        : !FilteredResidentInputRequested() ? "DISABLED_BY_ENV"
        : dense_replay_rejection != nullptr    ? dense_replay_rejection
        : (!resident_cache_entry || resident_cache_entry->batches.size() != 1)
            ? "RESIDENT_BATCH_NOT_SINGLE"
            : "ADMITTED";
    filtered_resident_input_swap = dense_family_enabled &&
        !ScanFiltersPushed(plan) &&
        FilteredResidentInputRequested() &&
        dense_replay_rejection == nullptr &&
        resident_cache_entry && resident_cache_entry->batches.size() == 1;
    const auto *dense_admission_trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
    if (dense_admission_trace && std::strcmp(dense_admission_trace, "1") == 0 &&
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
        // The dense input is keyed on this signature; an empty one is the
        // only refusal on the path that leaves no other trace behind, so
        // report it beside the names of the columns it needs to own.
        const auto dense_signature_bytes =
            resident_cache_entry && resident_cache_entry->batches.size() == 1
                ? FilteredResidentInputSignature(
                      plan, resident_cache_entry->batches[0]).size()
                : 0;
        string dense_filter_slots;
        if (resident_cache_entry && resident_cache_entry->batches.size() == 1) {
            const auto &resident_slots =
                resident_cache_entry->batches[0].resident_slots;
            for (auto source : plan.filter_input_indices) {
                const auto slot = source < resident_slots.size()
                                      ? resident_slots[source]
                                      : int32_t(-2);
                dense_filter_slots +=
                    (dense_filter_slots.empty() ? "" : ",") +
                    std::to_string(source) + ":" + std::to_string(slot);
            }
        }
        std::fprintf(stderr,
            "TQEX_PREPARED_MULTI_TRACE phase=filtered-input-admission enabled=%d reason=%s "
            "prepared_multi=%d prepared_count=%d fused=%d expressions=%llu string_filters=%llu string_case=%d "
            "string_transforms=%llu filter_program=%d filter_clauses=%llu filtered_topn=%d stage_graph=%d "
            "signature_bytes=%llu filter_inputs=%llu filter_slots=%s\n",
            int(filtered_resident_input_swap), dense_replay_reason,
            int(prepared_multi_count_window_enabled),
            int(prepared_count_window_enabled),
            int(plan.fused_expression_program != nullptr),
            static_cast<unsigned long long>(plan.expression_instructions.size()),
            static_cast<unsigned long long>(plan.string_filters.size()),
            int(plan.string_case != nullptr),
            static_cast<unsigned long long>(plan.string_transforms.size()),
            int(plan.filter_program != nullptr),
            static_cast<unsigned long long>(plan.filter_clauses.size()),
            int(plan.grouped_filtered_topn),
            int(plan.stage_graph != nullptr),
            static_cast<unsigned long long>(dense_signature_bytes),
            static_cast<unsigned long long>(plan.filter_input_indices.size()),
            dense_filter_slots.empty() ? "-" : dense_filter_slots.c_str());
    }
    prepared_multi_distinct_input_candidate = TryGetPreparedMultiDistinctWindowShape(
        plan, prepared_multi_distinct_window_shape, false);
    prepared_multi_distinct_window_candidate = prepared_multi_distinct_input_candidate &&
        plan.cuda_graph_policy == TqexFusionPolicy::AUTO;
    string prepared_multi_distinct_reason = prepared_multi_distinct_window_candidate
        ? "WAITING_FOR_IMMUTABLE_RESIDENT_INPUT" :
        prepared_multi_distinct_input_candidate ? "GRAPH_POLICY_DISABLED" : "SHAPE_REJECTED";
    if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled &&
        !prepared_count_window_enabled && !prepared_multi_count_window_enabled &&
        prepared_multi_distinct_window_candidate && resident_cache_hit && resident_cache_entry &&
        resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
        auto &cached = resident_cache_entry->batches[0];
        if (plan.varchar_dictionary_requests.empty() || cached.dictionary_sidecars_retained) {
            vector<ResidentVarcharDictionaryHandle> dictionaries(prepared_multi_distinct_window_shape.spec.window.key_count);
            for (idx_t key = 0; key < dictionaries.size(); ++key) {
                const auto &spec = prepared_multi_distinct_window_shape.spec.window.keys[key];
                if (spec.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                    const auto *runtime = WarmVarcharDictionaryRequest(NumericCast<idx_t>(spec.slot));
                    if (runtime) dictionaries[key] = runtime->handle;
                }
            }
            prepared_multi_distinct_window_enabled = TryPreparePreparedMultiDistinctWindow(
                plan, prepared_multi_distinct_window_shape, cached.batch, cached.resident_slots,
                cached.raw_column_count, cached.row_count,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), std::move(dictionaries),
                *varchar_dictionary_ledger, cached.prepared_multi_distinct_window, prepared_multi_distinct_reason);
        } else {
            prepared_multi_distinct_reason = "CACHED_DICTIONARY_SIDECARS_NOT_RETAINED";
        }
    }
    const auto *multi_trace = std::getenv("TQEX_PREPARED_MULTI_TRACE");
    if (multi_trace && std::strcmp(multi_trace, "1") == 0 && prepared_multi_distinct_input_candidate) {
        std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE family=distinct phase=admission candidate=%d enabled=%d "
            "resident=%d batches=%llu keys=%llu types=%llu sidecars=%d dictionary_requests=%llu reason=%s\n",
            int(prepared_multi_distinct_window_candidate), int(prepared_multi_distinct_window_enabled),
            int(resident_cache_hit), static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
            static_cast<unsigned long long>(plan.grouped_keys.size()), static_cast<unsigned long long>(plan.types.size()),
            int(resident_cache_entry && resident_cache_entry->batches.size() == 1 &&
                resident_cache_entry->batches[0].dictionary_sidecars_retained),
            static_cast<unsigned long long>(plan.varchar_dictionary_requests.size()),
            prepared_multi_distinct_reason.c_str());
    }
    if (multi_trace && std::strcmp(multi_trace, "1") == 0 &&
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
        try {
            const auto *cached = resident_cache_entry && resident_cache_entry->batches.size() == 1
                ? &resident_cache_entry->batches[0] : nullptr;
            std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE phase=constructor candidate=%d enabled=%d cache_hit=%d "
                "cache_build=%d complete=%d batches=%llu sidecars=%d rows=%lld raw_columns=%d requests=%llu "
                "dict_hit=%d grouped_graph=%d distinct_window=%d single_window=%d keys=%llu aggregates=%llu "
                "outputs=%llu expressions=%llu literals=%llu unordered=%d full_order=%d reason=%s cached_reason=%s\n",
                int(prepared_multi_count_window_candidate), int(prepared_multi_count_window_enabled), int(resident_cache_hit),
                int(resident_cache_build), int(resident_cache_entry && resident_cache_entry->complete),
                static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
                int(cached && cached->dictionary_sidecars_retained), static_cast<long long>(cached ? cached->row_count : -1),
                cached ? cached->raw_column_count : -1, static_cast<unsigned long long>(plan.varchar_dictionary_requests.size()),
                int(varchar_dictionary_hit_mode), int(grouped_topn_pipeline_hit), int(grouped_distinct_window_enabled),
                int(prepared_count_window_enabled), static_cast<unsigned long long>(plan.grouped_keys.size()),
                static_cast<unsigned long long>(plan.grouped_aggregates.size()), static_cast<unsigned long long>(plan.types.size()),
                static_cast<unsigned long long>(plan.expression_instructions.size()),
                static_cast<unsigned long long>(plan.grouped_literal_outputs.size()), int(plan.grouped_unordered_limit),
                int(plan.grouped_ordered_full), prepared_multi_admission_reason.c_str(),
                cached && cached->prepared_multi_count_window ? cached->prepared_multi_count_window->reason.c_str() : "none");
            for (idx_t i = 0; i < plan.grouped_keys.size(); ++i) {
                const auto &key = plan.grouped_keys[i];
                const auto *runtime = WarmVarcharDictionaryRequest(key.dictionary_source_index);
                std::fprintf(stderr, "TQEX_PREPARED_MULTI_TRACE key=%llu source=%llu type=%s dictionary_kind=%d "
                    "dictionary_source=%llu slot=%d owner_valid=%d domain=%llu\n",
                    static_cast<unsigned long long>(i), static_cast<unsigned long long>(key.runtime_source_index),
                    key.logical_type.ToString().c_str(), int(key.dictionary_kind),
                    static_cast<unsigned long long>(key.dictionary_source_index),
                    cached && key.runtime_source_index < cached->resident_slots.size() ? cached->resident_slots[key.runtime_source_index] : -1,
                    int(runtime && runtime->handle.Valid()),
                    static_cast<unsigned long long>(runtime && runtime->handle.Valid() ? runtime->handle.DictionaryId() : 0));
            }
        } catch (...) { /* Optional diagnostics must not affect execution. */ }
    }
    prepared_avg_input_candidate = TryGetPreparedAvgWindowShape(plan, prepared_avg_window_shape);
    string prepared_avg_admission_reason;
    if (prepared_avg_input_candidate && plan.cuda_graph_policy == TqexFusionPolicy::AUTO &&
        !grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&
        !prepared_multi_count_window_enabled && !prepared_multi_distinct_window_enabled &&
        resident_cache_hit && resident_cache_entry && resident_cache_entry->complete &&
        resident_cache_entry->batches.size() == 1 && varchar_dictionary_registry) {
        auto &cached = resident_cache_entry->batches[0];
        const auto *source = WarmVarcharDictionaryRequest(
            NumericCast<idx_t>(prepared_avg_window_shape.spec.value_slot));
        if (cached.dictionary_sidecars_retained && source) {
            prepared_avg_window_enabled = TryPreparePreparedAvgWindow(
                plan, prepared_avg_window_shape, cached.batch, cached.resident_slots,
                cached.raw_column_count, cached.row_count,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), source->handle,
                resident_cache_entry->pinned_dictionaries, *varchar_dictionary_registry,
                *varchar_dictionary_ledger, cached.prepared_avg_window, prepared_avg_admission_reason);
        }
    }
    const auto *avg_trace = std::getenv("TQEX_PREPARED_AVG_TRACE");
    if (avg_trace && std::strcmp(avg_trace, "1") == 0 && plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
        try {
        string cache_reason;
        const auto grouped_cache = CanUseGroupedResidentCache(plan, &cache_reason);
        const auto snapshot_cache = allow_execution_cache && CanUseUngroupedResidentCache(context, plan);
        const auto dictionary_cache = CanUseResidentCacheForCurrentDictionaries(plan);
        const auto *cached = resident_cache_entry && resident_cache_entry->batches.size() == 1
                                 ? &resident_cache_entry->batches[0] : nullptr;
        std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE phase=constructor candidate=%d enabled=%d "
            "grouped_cache=%d cache_reason=%s snapshot_cache=%d dictionary_cache=%d dict_hit=%d "
            "cache_hit=%d cache_build=%d batches=%llu complete=%d sidecars=%d raw_columns=%d rows=%lld "
            "keys=%llu aggregates=%llu outputs=%llu filtered_topn=%d expressions=%llu transforms=%llu "
            "requests=%llu length_only=%d having_index=%llu avg_index=%llu min_activity=%lld "
            "key_source=%d value_source=%d length_output=%llu limit=%lld offset=%lld reason=%s\n",
            int(prepared_avg_input_candidate), int(prepared_avg_window_enabled), int(grouped_cache), cache_reason.c_str(),
            int(snapshot_cache), int(dictionary_cache), int(varchar_dictionary_hit_mode),
            int(resident_cache_hit), int(resident_cache_build),
            static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
            int(resident_cache_entry && resident_cache_entry->complete), int(cached && cached->dictionary_sidecars_retained),
            cached ? cached->raw_column_count : -1, static_cast<long long>(cached ? cached->row_count : -1),
            static_cast<unsigned long long>(plan.grouped_keys.size()), static_cast<unsigned long long>(plan.grouped_aggregates.size()),
            static_cast<unsigned long long>(plan.types.size()), int(plan.grouped_filtered_topn),
            static_cast<unsigned long long>(plan.expression_instructions.size()), static_cast<unsigned long long>(plan.string_transforms.size()),
            static_cast<unsigned long long>(plan.varchar_dictionary_requests.size()), int(HasLengthOnlyCategoryTransforms(plan)),
            static_cast<unsigned long long>(plan.grouped_having_count_aggregate_index),
            static_cast<unsigned long long>(plan.grouped_order_avg_aggregate_index),
            static_cast<long long>(prepared_avg_window_shape.spec.min_activity_count),
            prepared_avg_window_shape.spec.key_slot, prepared_avg_window_shape.spec.value_slot,
            static_cast<unsigned long long>(prepared_avg_window_shape.length_output_source),
            static_cast<long long>(plan.grouped_limit), static_cast<long long>(plan.grouped_offset),
            prepared_avg_admission_reason.empty() ? "NOT_ATTEMPTED" : prepared_avg_admission_reason.c_str());
        if (plan.scan) for (idx_t i = 0; i < plan.scan->output_types.size(); ++i) {
            std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE scan_source=%llu type=%s slot=%d\n",
                static_cast<unsigned long long>(i), plan.scan->output_types[i].ToString().c_str(),
                cached && i < cached->resident_slots.size() ? cached->resident_slots[i] : -1);
        }
        for (idx_t i = 0; i < plan.grouped_aggregates.size(); ++i) {
            const auto &aggregate = plan.grouped_aggregates[i];
            std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE aggregate=%llu kind=%d input=%d runtime=%llu scalar=%d\n",
                static_cast<unsigned long long>(i), aggregate.backend_spec.kind, aggregate.backend_spec.input_index,
                static_cast<unsigned long long>(aggregate.runtime_input_index), aggregate.backend_spec.scalar_type);
        }
        for (const auto &transform : plan.string_transforms) {
            std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE transform=%d input=%llu output=%llu\n", transform.kind,
                static_cast<unsigned long long>(transform.input_index), static_cast<unsigned long long>(transform.output_index));
        }
        for (const auto &request : plan.varchar_dictionary_requests) {
            const auto *runtime = WarmVarcharDictionaryRequest(request.output_source);
            std::fprintf(stderr, "TQEX_PREPARED_AVG_TRACE request_source=%llu category_only=%d raw=%d selected_decode=%d owner=%d\n",
                static_cast<unsigned long long>(request.output_source), int(request.category_transform_only),
                int(request.requires_raw_varchar), int(request.selected_decode_only), int(runtime && runtime->handle.Valid()));
        }
        } catch (...) { /* Optional host diagnostics must not affect execution. */ }
    }
    if (allow_execution_cache && CanUseJoinedAggregateResidentCache(context, plan)) {
        joined_cache_guard =
            unique_lock<mutex>(resident_joined_aggregate_cache_lock);
        const auto cache_key = JoinedAggregateResidentCacheKey(plan);
        auto cache_owner = resident_joined_aggregate_cache
                               ? resident_joined_aggregate_cache->owner.lock()
                               : nullptr;
        const bool cache_matches =
            resident_joined_aggregate_cache &&
            resident_joined_aggregate_cache->complete && cache_owner &&
            cache_owner.get() == hook_state.get() &&
            resident_joined_aggregate_cache->key == cache_key;
        if (cache_matches) {
            joined_cache_entry = resident_joined_aggregate_cache;
            joined_cache_hit = true;
            hook_state_ref->RecordJoinedResultCache(
                true, joined_cache_entry->byte_size);
        } else {
            DestroyResidentJoinedAggregateCache();
            resident_joined_aggregate_cache =
                new ResidentJoinedAggregateCacheEntry(
                    cache_key, plan.aggregate_backend, hook_state);
            joined_cache_entry = resident_joined_aggregate_cache;
            joined_cache_build = true;
        }
    }
    if (allow_execution_cache && CanUseStageGraphResidentCache(context, plan)) {
        stage_cache_guard =
            unique_lock<mutex>(resident_stage_graph_cache_lock);
        const auto cache_key = StageGraphResidentCacheKey(plan);
        auto cache_owner = resident_stage_graph_cache
                               ? resident_stage_graph_cache->owner.lock()
                               : nullptr;
        const bool cache_matches =
            resident_stage_graph_cache &&
            resident_stage_graph_cache->complete && cache_owner &&
            cache_owner.get() == hook_state.get() &&
            resident_stage_graph_cache->key == cache_key;
        if (cache_matches) {
            stage_cache_entry = resident_stage_graph_cache;
            stage_cache_hit = true;
            hook_state_ref->RecordStageScanCache(
                true, stage_cache_entry->byte_size);
        } else {
            DestroyResidentStageGraphCache();
            resident_stage_graph_cache = new ResidentStageGraphCacheEntry(
                cache_key, plan.aggregate_backend, hook_state);
            stage_cache_entry = resident_stage_graph_cache;
            stage_cache_build = true;
        }
    }
    if (!filtered_scan_pruned_empty && !fast_min_max_from_storage &&
        NeedsPrimaryScanInitialization(plan.kind, resident_cache_hit)) {
        if (plan.scan->function.name == "seq_scan" && plan.scan->bind_data) {
            auto &tbl = plan.scan->bind_data->Cast<TableScanBindData>().table;
            if (tbl.IsDuckTable()) {
                if (auto tz = FindTzdbForDuckTable(context, tbl.Cast<DuckTableEntry>())) {
                    auto eff = make_uniq<NativeScanSpec>();
                    eff->function = MakeTzdbScanTableFunction(!plan.scan->projection_ids.empty());
                    eff->bind_data = MakeTzdbScanBindData(std::move(tz));
                    eff->output_types = plan.scan->output_types;
                    eff->column_ids = plan.scan->column_ids;
                    eff->projection_ids = plan.scan->projection_ids;
                    if (plan.scan->table_filters) {
                        eff->table_filters = plan.scan->table_filters->Copy();
                    }
                    tzdb_effective_primary_scan = std::move(eff);
                }
            }
        }
        const auto &scan = EffectivePrimaryScan(*plan.scan);
        if (scan.function.init_global) {
            if (plan.kind == NativePlanKind::ORDERED_FILTERED_SCAN &&
                (CanUseOrderedPersistentTopN(plan) || CanUseLateFetchWindow(plan)) && ScanFiltersPushed(plan) &&
                !resident_cache_hit && !resident_cache_build &&
                (CanReadRawVarchar(plan) || CanPreferRawTimestampWindow(plan)) &&
                !plan.ordered_sort_keys.empty() && !plan.ordered_sort_keys[0].null_order &&
                (plan.ordered_sort_keys[0].type.id() == LogicalTypeId::TIMESTAMP ||
                 plan.ordered_sort_keys[0].type.id() == LogicalTypeId::INTEGER ||
                 plan.ordered_sort_keys[0].type.id() == LogicalTypeId::BIGINT) &&
                OrderedWindowLimit(plan) <= 32 && plan.aggregate_backend.Metadata()->DeviceIndex() >= 0 &&
                plan.aggregate_backend.Metadata()->HostWindowAPI()) {
                const auto &key = plan.ordered_sort_keys[0];
                window_storage_bound = make_shared_ptr<DynamicFilterData>();
                window_scan_filters = scan.table_filters->Copy();
                window_scan_filters->PushFilter(ColumnIndex(key.source_index),
                    make_uniq<OptionalFilter>(make_uniq<DynamicFilter>(window_storage_bound)));
            }
            TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids,
                                         scan.projection_ids, window_scan_filters ? window_scan_filters.get() : scan.table_filters.get());
            scan_global_state = scan.function.init_global(context, input);
        }
    }
    if (plan.kind == NativePlanKind::UNGROUPED_AGGREGATE_SCAN) {
        D_ASSERT(plan.aggregate_backend);
        prepared_ungrouped_candidate = TryGetPreparedUngroupedAggregateShape(
            plan, prepared_ungrouped_shape, false);
        string prepared_ungrouped_reason = prepared_ungrouped_candidate ? "NO_COMPLETE_WARM_INPUT" : "SHAPE_REJECTED";
        if (prepared_ungrouped_candidate && resident_cache_hit && resident_cache_entry &&
            resident_cache_entry->complete && resident_cache_entry->batches.size() == 1) {
            auto &cached = resident_cache_entry->batches[0];
            prepared_ungrouped_enabled = TryPreparePreparedUngroupedAggregate(context, plan,
                prepared_ungrouped_shape, cached.batch, cached.resident_slots, cached.raw_column_count,
                cached.row_count, resident_cache_entry->batches.size(),
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cached.batch)), *varchar_dictionary_ledger,
                cached.prepared_ungrouped_aggregate, prepared_ungrouped_reason);
        }
        const auto *scalar_trace = std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
        if (scalar_trace && std::strcmp(scalar_trace, "1") == 0) {
            std::fprintf(stderr, "TQEX_PREPARED_UNGROUPED_TRACE phase=constructor candidate=%d enabled=%d "
                "cache_hit=%d batches=%llu complete=%d reason=%s\n", int(prepared_ungrouped_candidate),
                int(prepared_ungrouped_enabled), int(resident_cache_hit),
                static_cast<unsigned long long>(resident_cache_entry ? resident_cache_entry->batches.size() : 0),
                int(resident_cache_entry && resident_cache_entry->complete), prepared_ungrouped_reason.c_str());
        }
        if (!prepared_ungrouped_enabled && !fast_min_max_from_storage) {
            if (plan.aggregate_backend.full.valid()) {
                ungrouped_aggregate_deferred = true;
            } else {
                InitializeUngroupedAggregateState(plan);
            }
        }
    } else if (plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN) {
        D_ASSERT(plan.aggregate_backend);
        if (!grouped_topn_pipeline_hit && !grouped_distinct_window_enabled && !prepared_count_window_enabled &&
            !prepared_multi_count_window_enabled && !prepared_multi_distinct_window_enabled && !prepared_avg_window_enabled) {
        const auto *warm_dictionary_count_request =
            plan.grouped_dictionary_count_once_eligible
                ? WarmVarcharDictionaryRequest(
                      plan.grouped_group_key_input_index)
                : nullptr;
        grouped_dictionary_count_once_enabled =
            warm_dictionary_count_request &&
            warm_dictionary_count_request->request.selected_decode_only &&
            !warm_dictionary_count_request->request.requires_raw_varchar;
        const auto *warm_dictionary_distinct_request =
            plan.grouped_dictionary_distinct_once_eligible
                ? WarmVarcharDictionaryRequest(
                      plan.grouped_group_key_input_index)
                : nullptr;
        grouped_dictionary_distinct_once_enabled =
            !grouped_dictionary_count_once_enabled &&
            warm_dictionary_distinct_request &&
            warm_dictionary_distinct_request->request
                .selected_decode_only &&
            !warm_dictionary_distinct_request->request
                 .requires_raw_varchar;
        grouped_numeric_pair_count_window_enabled =
            resident_cache_hit &&
            numeric_pair_count_window_qualification.eligible;
        grouped_temporal_minute_count_enabled =
            resident_cache_hit &&
            temporal_minute_count_qualification.eligible;
        grouped_unique_count_enabled = CanUseGroupedUniqueCount(plan);
        grouped_distinct_once_enabled = CanUseGroupedDistinctOnce(plan);
        grouped_string_case_dictionary_enabled =
            CanUseStringCaseDictionary(plan);
        grouped_direct_dictionary_keys_enabled =
            CanUseDirectGroupedDictionaryKeys(plan);
        grouped_multi_key_count_once_enabled =
            multi_key_count_once_qualification.eligible &&
            (resident_cache_build || resident_cache_hit) &&
            !numeric_pair_count_window_qualification.eligible &&
            (!plan.string_case || grouped_string_case_dictionary_enabled) &&
            (grouped_direct_dictionary_keys_enabled ||
             std::none_of(plan.grouped_keys.begin(), plan.grouped_keys.end(),
                [](const NativeGroupedKeySpec &key) {
                    return key.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::DIRECT;
                }));
        if (!grouped_window_enabled && !grouped_dictionary_count_once_enabled &&
            !grouped_dictionary_distinct_once_enabled &&
            !grouped_numeric_pair_count_window_enabled &&
            !grouped_multi_key_count_once_enabled &&
            !grouped_temporal_minute_count_enabled &&
            !grouped_unique_count_enabled &&
            !grouped_distinct_once_enabled) {
            generic_grouped_deferred = plan.aggregate_backend.full.valid() ||
                CanDeferGroupedReductionState(plan, *this);
            if (!generic_grouped_deferred) InitializeGenericGroupedState(plan);
        }
        grouped_filter_program = plan.filter_program;
        grouped_string_filter_programs = plan.string_filter_programs;
        }
    } else if (plan.kind == NativePlanKind::LINEAR_AGGREGATE_SCAN) {
        D_ASSERT(plan.aggregate_backend);
        // Defer linear_aggregate_program initialization until fallback if the resident
        // compressed GPU linear-aggregate fast path is bypassed.
    } else if (plan.kind == NativePlanKind::FILTERED_SCAN) {
        D_ASSERT(plan.aggregate_backend);
        if (!filtered_scan_pruned_empty) {
            filtered_output_columns.resize(plan.types.size());
        }
    } else if (plan.kind == NativePlanKind::JOIN_UNGROUPED_AGGREGATE ||
               plan.kind == NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
        D_ASSERT(plan.aggregate_backend);
        D_ASSERT(plan.join);
        if (plan.kind ==
            NativePlanKind::PERSISTENT_JOIN_UNGROUPED_DECIMAL_AGGREGATE) {
            if (plan.join->strategy != NativeJoinStrategy::PERSISTENT ||
                plan.join->key_scalar_types.empty() ||
                plan.join->initial_build_capacity < 0 ||
                plan.join->max_build_rows <= 0 ||
                plan.join->initial_build_capacity >
                    plan.join->max_build_rows) {
                throw InternalException(
                    "persistent native join plan has invalid bounded state metadata");
            }
            if (!joined_cache_hit) {
                joined_persistent_hash_program =
                    plan.aggregate_backend->CreatePersistentHashJoin(
                        plan.join->key_scalar_types,
                        TQEX_HASH_JOIN_KIND_INNER, true, false,
                        plan.join->initial_build_capacity,
                        plan.join->max_build_rows);
            }
            if (!plan.joined_expression_instructions.empty() &&
                !plan.joined_expression_program) {
                throw InternalException(
                    "persistent native join expression program was not prepared");
            }
        }
        joined_string_bool_programs.reserve(plan.joined_string_bools.size());
        for (auto &string_bool : plan.joined_string_bools) {
            tqex_string_predicate predicate {};
            predicate.kind = string_bool.predicate.kind;
            predicate.like_kind = string_bool.predicate.like_kind;
            predicate.negate = string_bool.predicate.negate;
            predicate.literal.bytes = string_bool.predicate.literal.data();
            predicate.literal.byte_length =
                NumericCast<int64_t>(string_bool.predicate.literal.size());
            joined_string_bool_programs.push_back(
                plan.aggregate_backend->CreateStringFilter(predicate));
        }
        joined_decimal_programs.reserve(plan.joined_decimal_aggregates.size());
        joined_decimal_results.resize(plan.joined_decimal_aggregates.size());
        for (auto &aggregate : plan.joined_decimal_aggregates) {
            tqex_decimal_affine_product_sum_spec affine_spec {};
            affine_spec.lhs_width = aggregate.decimal_spec.lhs_width;
            affine_spec.lhs_scale = aggregate.decimal_spec.lhs_scale;
            affine_spec.rhs_width = aggregate.decimal_spec.rhs_width;
            affine_spec.rhs_scale = aggregate.decimal_spec.rhs_scale;
            affine_spec.rhs_multiplier = aggregate.rhs_multiplier;
            affine_spec.rhs_offset = aggregate.rhs_offset;
            affine_spec.product_width = aggregate.decimal_spec.product_width;
            affine_spec.product_scale = aggregate.decimal_spec.product_scale;
            affine_spec.aggregate_width = aggregate.decimal_spec.aggregate_width;
            affine_spec.aggregate_scale = aggregate.decimal_spec.aggregate_scale;
            affine_spec.predicate_bool_slot = -1;
            joined_decimal_programs.push_back(
                plan.aggregate_backend->CreateDecimalAffineProductSum(affine_spec));
        }
    }
}

void TqexExecutionSourceState::UpdateUngroupedAggregates(
 const NativePlan &plan, const tqex_batch_state *batch,
 const vector<int32_t> &resident_slots,
 const vector<int64_t> *exact_string_distinct_cardinality) {
    vector<tqex_aggregate_batch_input> inputs;
    unordered_set<int32_t> incompatible_inputs;
    for (const auto &aggregate : plan.aggregates) {
        const auto input_index = aggregate.backend_spec.input_index;
        const auto data_slot =
            input_index < 0
                ? -1
                : resident_slots[NumericCast<idx_t>(input_index)];
        const auto existing = std::find_if(
            inputs.begin(), inputs.end(),
            [&](const tqex_aggregate_batch_input &input) {
                return input.input_index == input_index;
            });
        if (existing == inputs.end()) {
            inputs.push_back({input_index, data_slot});
        } else if (existing->data_slot != data_slot) {
            throw InternalException(
                "native aggregate input maps to inconsistent resident slots");
        }
        const auto kind = aggregate.backend_spec.kind;
        const auto additive =
            kind == TQEX_AGGREGATE_KIND_COUNT_STAR ||
            kind == TQEX_AGGREGATE_KIND_COUNT_VALUE ||
            kind == TQEX_AGGREGATE_KIND_SUM ||
            kind == TQEX_AGGREGATE_KIND_AVG;
        if (!additive || aggregate.string_distinct ||
            aggregate.decimal_product_sum) {
            incompatible_inputs.insert(input_index);
        }
    }

    vector<tqex_aggregate_batch_input> compatible;
    vector<tqex_aggregate_batch_input> legacy;
    for (const auto &input : inputs) {
        if (incompatible_inputs.find(input.input_index) ==
            incompatible_inputs.end()) {
            compatible.push_back(input);
        } else {
            legacy.push_back(input);
        }
    }
    if (plan.aggregate_backend.Metadata()->DeviceIndex() >= 0 &&
        compatible.size() >= 2) {
        plan.aggregate_backend->UpdateManyFromBatch(
            aggregate_state, batch, compatible);
    } else {
        legacy.insert(legacy.end(), compatible.begin(),
                      compatible.end());
    }

    unordered_set<int32_t> updated_legacy_inputs;
    for (idx_t aggregate_index = 0;
         aggregate_index < plan.aggregates.size(); aggregate_index++) {
        const auto &aggregate = plan.aggregates[aggregate_index];
        const auto input_index = aggregate.backend_spec.input_index;
        if (incompatible_inputs.find(input_index) ==
            incompatible_inputs.end()) {
            continue;
        }
        if (aggregate.decimal_product_sum) {
            const auto lhs = NumericCast<idx_t>(input_index);
            const auto rhs = NumericCast<idx_t>(
                aggregate.decimal_rhs_input_index);
            plan.aggregate_backend->UpdateDecimalProductSumFromBatch(
                *decimal_product_sum_programs[aggregate_index], batch,
                resident_slots[lhs], resident_slots[rhs]);
            continue;
        }
        if (aggregate.string_distinct) {
            if (exact_string_distinct_cardinality &&
                aggregate_index <
                    exact_string_distinct_cardinality->size() &&
                (*exact_string_distinct_cardinality)[aggregate_index] >=
                    0) {
                continue;
            }
            const auto source = NumericCast<idx_t>(input_index);
            plan.aggregate_backend->UpdateStringDistinct(
                *string_distinct_programs[aggregate_index], batch,
                resident_slots[source]);
            continue;
        }
        if (updated_legacy_inputs.insert(input_index).second) {
            plan.aggregate_backend->UpdateFromBatch(
                aggregate_state, input_index, batch,
                input_index < 0
                    ? -1
                    : resident_slots[NumericCast<idx_t>(input_index)]);
        }
    }
    for (const auto &input : legacy) {
        if (incompatible_inputs.find(input.input_index) !=
            incompatible_inputs.end()) {
            continue;
        }
        plan.aggregate_backend->UpdateFromBatch(
            aggregate_state, input.input_index, batch, input.data_slot);
    }
}

void TqexExecutionSourceState::EnsureDeferredProgramsPrepared(const NativePlan &plan) {
    if (!plan.expression_instructions.empty() && !plan.expression_program) {
        plan.expression_program = plan.aggregate_backend->CreateExpression(
            plan.expression_instructions, plan.expression_outputs);
    }
    if (plan.string_filter_programs.size() < plan.string_filters.size()) {
        plan.string_filter_programs.clear();
        for (const auto &string_filter : plan.string_filters) {
            tqex_string_predicate predicate {};
            predicate.kind = string_filter.kind;
            predicate.like_kind = string_filter.like_kind;
            predicate.negate = string_filter.negate;
            predicate.literal.bytes = string_filter.literal.data();
            predicate.literal.byte_length = NumericCast<int64_t>(string_filter.literal.size());
            plan.string_filter_programs.push_back(
                plan.aggregate_backend->CreateStringFilter(predicate));
        }
    }
    if (plan.string_case && !plan.string_case_program) {
        plan.string_case_program = plan.aggregate_backend->CreateStringCase();
    }
    if (plan.string_transform_programs.size() < plan.string_transforms.size()) {
        plan.string_transform_programs.clear();
        for (const auto &transform : plan.string_transforms) {
            plan.string_transform_programs.push_back(
                plan.aggregate_backend->CreateStringTransform(transform.kind));
        }
    }
    if (grouped_string_filter_programs.size() < plan.string_filter_programs.size()) {
        grouped_string_filter_programs = plan.string_filter_programs;
    }
}

void TqexExecutionSourceState::InitializeUngroupedAggregateState(const NativePlan &plan) {
    EnsureDeferredProgramsPrepared(plan);
    vector<tqex_aggregate_spec> specs;
    specs.reserve(plan.aggregates.size());
    for (auto &aggregate : plan.aggregates) {
        auto backend_spec = aggregate.backend_spec;
        if (aggregate.string_distinct || aggregate.decimal_product_sum) {
            backend_spec.kind = TQEX_AGGREGATE_KIND_COUNT_STAR;
            backend_spec.input_index = -1;
        }
        string_distinct_programs.push_back(
            aggregate.string_distinct
                ? plan.aggregate_backend->CreateStringDistinct()
                : nullptr);
        decimal_product_sum_programs.push_back(
            aggregate.decimal_product_sum
                ? plan.aggregate_backend->CreateDecimalProductSum(
                      aggregate.decimal_spec)
                : nullptr);
        specs.push_back(backend_spec);
    }
    aggregate_state = plan.aggregate_backend->Create(specs);
}

void TqexExecutionSourceState::InitializeGenericGroupedState(const NativePlan &plan) {
    EnsureDeferredProgramsPrepared(plan);
    vector<tqex_grouped_aggregate_spec> specs;
    specs.reserve(plan.grouped_numeric_aggregate_output_indices.size());
    for (auto output_index : plan.grouped_numeric_aggregate_output_indices) {
        if (output_index >= plan.grouped_aggregates.size() ||
            plan.grouped_aggregates[output_index].string_min) {
            throw InternalException(
                "native grouped numeric aggregate mapping is invalid");
        }
        specs.push_back(
            plan.grouped_aggregates[output_index].backend_spec);
    }
    grouped_state = plan.requires_group_key_encoding
                        ? plan.aggregate_backend->CreateGroupedBounded(
                              specs,
                              std::min<int64_t>(1024,
                                                plan.grouped_group_count),
                              plan.grouped_group_count,
                              plan.grouped_group_key_scalar_type)
                        : plan.aggregate_backend->CreateGroupedAggregate(
                              specs, plan.grouped_group_count,
                              plan.grouped_group_key_scalar_type);
    grouped_string_min_programs.resize(plan.grouped_aggregates.size());
    grouped_string_min_results.resize(plan.grouped_aggregates.size());
    for (idx_t aggregate_index = 0;
         aggregate_index < plan.grouped_aggregates.size();
         aggregate_index++) {
        if (plan.grouped_aggregates[aggregate_index].string_min) {
            grouped_string_min_programs[aggregate_index] =
                plan.aggregate_backend->CreateGroupedStringMin(
                    plan.grouped_group_count);
        }
    }
    if (plan.requires_group_key_encoding) {
        if (plan.grouped_keys.size() > 1) {
            vector<int32_t> scalar_types;
            scalar_types.reserve(plan.grouped_keys.size());
            for (auto &key : plan.grouped_keys) {
                scalar_types.push_back(
                    grouped_string_case_dictionary_enabled &&
                            key.dictionary_kind ==
                                NativeGroupedKeySpec::DictionaryKind::STRING_CASE
                        ? TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32
                        : key.encoder_scalar_type);
            }
            grouped_composite_group_key_program =
                plan.aggregate_backend->CreateCompositeGroupKey(scalar_types);
        } else {
            grouped_group_key_program = plan.aggregate_backend->CreateGroupKey(
                grouped_string_case_dictionary_enabled &&
                        !plan.grouped_keys.empty() &&
                        plan.grouped_keys[0].dictionary_kind ==
                            NativeGroupedKeySpec::DictionaryKind::STRING_CASE
                    ? TQEX_GROUP_KEY_SCALAR_INT32
                    : plan.grouped_group_key_encoder_scalar_type);
        }
    }
}

TqexExecutionSourceState::~TqexExecutionSourceState() {
    if (aggregate_state && aggregate_backend) {
        aggregate_backend->Destroy(aggregate_state);
    }
    if (joined_build_batch && aggregate_backend) {
        aggregate_backend->DestroyBatch(joined_build_batch);
        joined_build_batch = nullptr;
    }
    if (resident_cache_build && resident_cache_entry &&
        !resident_cache_entry->complete &&
        resident_ungrouped_cache == resident_cache_entry) {
        DestroyResidentUngroupedCache();
        resident_cache_entry = nullptr;
    }
    if (stage_cache_build && stage_cache_entry &&
        !stage_cache_entry->complete &&
        resident_stage_graph_cache == stage_cache_entry) {
        DestroyResidentStageGraphCache();
        stage_cache_entry = nullptr;
    }
    if (joined_cache_build && joined_cache_entry &&
        !joined_cache_entry->complete &&
        resident_joined_aggregate_cache == joined_cache_entry) {
        DestroyResidentJoinedAggregateCache();
        joined_cache_entry = nullptr;
    }
}

bool TqexExecutionSourceState::CanReadRawVarchar(const NativePlan &plan) const {
    if (varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::OFF) {
        return true;
    }
    // A pushed scan can acquire full-domain dictionaries but cannot build
    // one. Keep the dictionary path whenever any requested handle is live.
    if (varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO ||
        !ScanFiltersPushed(plan)) {
        return false;
    }
    for (const auto &request : varchar_dictionary_requests) {
        if (request->handle.Valid()) {
            return false;
        }
    }
    return true;
}

bool TqexExecutionSourceState::CanPreferRawTimestampWindow(const NativePlan &plan) const {
    if (varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO ||
        resident_cache_hit || resident_cache_build || !ScanFiltersPushed(plan) ||
        !CanUseOrderedPersistentTopN(plan) || plan.ordered_late_materialized ||
        !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        !plan.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly() ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() != 0 ||
        !plan.aggregate_backend.Metadata()->HostWindowAPI() ||
        plan.filter_program || !plan.filter_clauses.empty() || plan.expression_program ||
        plan.fused_expression_program || !plan.expression_instructions.empty() ||
        plan.string_case || !plan.string_transforms.empty() ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2 ||
        plan.ordered_sort_keys[0].type != LogicalType::TIMESTAMP ||
        plan.ordered_sort_keys[0].null_order || plan.ordered_output_sources.size() != 1 ||
        OrderedWindowLimit(plan) > 32)
        return false;
    // A small window can prune on the timestamp before copying string
    // payloads. Keep complete binary keys for the surviving timestamp ties.
    const auto source = plan.ordered_output_sources[0];
    const auto &type = plan.scan->output_types[source];
    return type == LogicalType::VARCHAR && StringType::GetCollation(type).empty() &&
           (plan.ordered_sort_keys.size() == 1 ||
            (plan.ordered_sort_keys[1].source_index == source &&
             plan.ordered_sort_keys[1].type == type));
}

void TqexExecutionSourceState::PublishStorageBound(const Value &value, bool descending) {
    if (!window_storage_bound || value.IsNull()) return;
    lock_guard<mutex> guard(window_storage_bound->lock);
    if (!window_storage_bound->initialized) {
        window_storage_bound->filter = make_uniq<ConstantFilter>(descending
            ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_LESSTHANOREQUALTO, value);
        window_storage_bound->initialized = true;
    } else {
        window_storage_bound->filter->constant = value;
    }
}

} // namespace exec_detail

// --- Frozen shared helpers declared in runtime/exec_shared_types.hpp ---

bool ScanFiltersPushed(const NativePlan &plan) {
    return plan.scan && plan.scan->table_filters &&
           !plan.scan->table_filters->filters.empty();
}

NativeScanRuntimeState CreateNativeScanRuntimeState(ExecutionContext &context,
                                                    const NativeScanSpec &scan,
                                                    TableFilterSet *filters,
                                                    bool initialize_local) {
    NativeScanRuntimeState result;
    auto *table_filters = filters ? filters : scan.table_filters.get();
    if (scan.function.init_global) {
        TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                     table_filters);
        result.global_state = scan.function.init_global(context.client, input);
    }
    if (initialize_local && scan.function.init_local) {
        TableFunctionInitInput input(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                     table_filters);
        result.local_state = scan.function.init_local(context, input, result.global_state.get());
    }
    return result;
}

idx_t NativeScanParallelThreads(const NativePlan &plan,
                                GlobalTableFunctionState *global_state,
                                bool dictionary_coded_string_keys, bool raw_distinct) {
    if (!global_state ||
        !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan") {
        return 1;
    }
    // Only floating-point *inputs* are order sensitive: their SUM/AVG would
    // change with a parallel reduction order. Integer inputs keep exact
    // integer state (including AVG, which divides once at finalize), so a
    // floating *result* type does not force the serial path. Parallel group
    // discovery may permute equal keys at an ORDER BY ... LIMIT boundary,
    // which SQL leaves unspecified.
    //
    // Grouped queries with integer AVG payloads benefit directly because their
    // integer sums are exact; raw string transform correctness under parallel
    // scans is preserved via buffer ownership in ParallelChunkScan rather than
    // by serializing this path.
    const auto floating_type = [](const LogicalType &type) {
        return type.id() == LogicalTypeId::FLOAT ||
               type.id() == LogicalTypeId::DOUBLE;
    };
    for (const auto &aggregate : plan.aggregates) {
        if (floating_type(aggregate.input_type)) {
            return 1;
        }
    }
    for (const auto &aggregate : plan.grouped_aggregates) {
        if (floating_type(aggregate.input_type)) {
            return 1;
        }
    }
    // A selective numeric predicate used to force this scan serial because the
    // per-2048-row hand-off cost dominated. ParallelChunkScan now batches
    // numeric rows into 32K-row hand-offs, keeping selective filters fast on
    // parallel workers.
    const bool filtered = ScanFiltersPushed(plan);
    // The raw VARCHAR group-key encoder's all-selected fast path is
    // discovery-order sensitive: an unfiltered parallel scan can shift group
    // counts. Filtered batches exercise the selection path and stay exact, so
    // unfiltered string-key grouping stays serial unless every VARCHAR key is
    // bound to an authoritative dictionary. Dictionary-coded batches have
    // exact code/count pairs, so only the (SQL-unspecified) tie order at the
    // ORDER BY ... LIMIT boundary can differ.
    if (!filtered && !dictionary_coded_string_keys) {
        for (const auto &key : plan.grouped_keys) {
            if (key.logical_type.id() == LogicalTypeId::VARCHAR) {
                return 1;
            }
        }
        if (plan.grouped_keys.empty() &&
            plan.grouped_group_key_type.id() == LogicalTypeId::VARCHAR) {
            return 1;
        }
    }
    const bool unfiltered_grouped =
        plan.kind == NativePlanKind::GROUPED_AGGREGATE_SCAN && !filtered &&
        !exec_detail::CanUseGroupedResidentCache(plan);
    if (!filtered && !unfiltered_grouped && !raw_distinct) {
        return 1;
    }
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::LINEAR_AGGREGATE_SCAN &&
        plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN) {
        return 1;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        TqexGetTableTotalRows(bind.table) < 4ULL * 1024ULL * 1024ULL) {
        return 1;
    }
    idx_t max_threads = global_state->MaxThreads();
    const auto *configured = std::getenv("TQEX_NATIVE_SCAN_THREADS");
    if (configured && *configured) {
        char *end = nullptr;
        errno = 0;
        const auto parsed = std::strtoull(configured, &end, 10);
        if (errno == 0 && end != configured && *end == '\0') {
            max_threads = parsed;
        }
    }
    if (max_threads > 8) {
        max_threads = 8;
    }
    return max_threads < 2 ? 1 : max_threads;
}

StorageIndex ResolveLateFetchStorageIndex(TableCatalogEntry &table,
                                          const ColumnIndex &column_id) {
    if (column_id.IsRowIdColumn() || column_id.IsVirtualColumn()) {
        throw InternalException(
            "late-materialized output must resolve to a stored table column");
    }
    auto result = exec_detail::TransformLateFetchStorageIndex(column_id);
    result.SetIndex(table.GetColumn(column_id.ToLogical()).StorageOid());
    return result;
}

namespace {

// Lightweight persistent worker pool for wide-row point materialization (avoids per-query
// pthread_create latency on repeated hot Top-N / point-lookup queries).
class WideFetchThreadPool {
public:
    explicit WideFetchThreadPool(size_t num_workers) : num_workers_(num_workers) {
        for (size_t i = 0u; i < num_workers_; ++i) {
            std::thread([this]() { WorkerLoop(); }).detach();
        }
    }

    size_t Size() const { return num_workers_; }

    void ParallelFor(size_t total, const std::function<void(size_t)> &fn) {
        if (total == 0u) return;
        if (total == 1u || num_workers_ == 0u) {
            for (size_t i = 0u; i < total; ++i) fn(i);
            return;
        }
        Batch batch(total, &fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            batches_.push_back(&batch);
        }
        cv_.notify_all();
        for (;;) {
            const size_t idx = batch.next.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= total) break;
            fn(idx);
            batch.done.fetch_add(1u, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = batches_.begin(); it != batches_.end(); ++it) {
                if (*it == &batch) {
                    batches_.erase(it);
                    break;
                }
            }
        }
        {
            std::unique_lock<std::mutex> dlk(batch.wait_mu);
            batch.wait_cv.wait(dlk, [&]() {
                return batch.done.load(std::memory_order_acquire) >= total &&
                       batch.active_workers.load(std::memory_order_acquire) == 0u;
            });
        }
    }

private:
    struct Batch {
        size_t total;
        std::atomic<size_t> next;
        std::atomic<size_t> done;
        std::atomic<size_t> active_workers;
        const std::function<void(size_t)> *fn;
        std::mutex wait_mu;
        std::condition_variable wait_cv;
        Batch(size_t t, const std::function<void(size_t)> *f)
            : total(t), next(0u), done(0u), active_workers(0u), fn(f) {}
    };

    void WorkerLoop() {
        for (;;) {
            Batch *b = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    for (size_t i = 0u; i < batches_.size(); ++i) {
                        if (batches_[i]->next.load(std::memory_order_relaxed) <
                            batches_[i]->total) {
                            return true;
                        }
                    }
                    return false;
                });
                for (size_t i = 0u; i < batches_.size(); ++i) {
                    Batch *cand = batches_[i];
                    if (cand->next.load(std::memory_order_relaxed) < cand->total) {
                        cand->active_workers.fetch_add(1u, std::memory_order_acq_rel);
                        b = cand;
                        break;
                    }
                }
            }
            if (!b) continue;
            for (;;) {
                const size_t idx = b->next.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= b->total) break;
                (*b->fn)(idx);
                b->done.fetch_add(1u, std::memory_order_release);
            }
            {
                std::lock_guard<std::mutex> dlk(b->wait_mu);
                b->active_workers.fetch_sub(1u, std::memory_order_release);
                b->wait_cv.notify_one();
            }
        }
    }

    size_t num_workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Batch *> batches_;
};

WideFetchThreadPool &GetWideFetchPool() {
    static WideFetchThreadPool *inst = new WideFetchThreadPool(8u);
    return *inst;
}

} // namespace

bool TqexFetchTzdbRowsFast(ClientContext &ctx, const TzdbTableHandle &tz,
                           const std::vector<uint64_t> &rids,
                           const std::vector<uint32_t> &col_ids,
                           const vector<LogicalType> &out_types, DataChunk &out,
                           std::string &err) {
    const idx_t out_n = static_cast<idx_t>(rids.size());
    if (out_n == 0) {
        out.SetCardinality(0);
        return true;
    }
    const size_t n_cols = col_ids.size();
    if (n_cols != out_types.size() || out.ColumnCount() != n_cols) {
        err = "TqexFetchTzdbRowsFast output arity mismatch";
        return false;
    }

    const auto &tz_types = tz.duckdb_types();
    bool exact_types_match = (out_n <= STANDARD_VECTOR_SIZE);
    for (size_t c = 0u; c < n_cols; ++c) {
        if (col_ids[c] >= tz.num_cols()) {
            err = "TqexFetchTzdbRowsFast column index out of range";
            return false;
        }
        if (exact_types_match &&
            (out.data[c].GetType() != tz_types[col_ids[c]] ||
             out_types[c] != tz_types[col_ids[c]])) {
            exact_types_match = false;
        }
    }

    // For narrow projections or large row batches (where FetchRowsByIds64 already parallelizes
    // across columns internally), fetch directly into `out` when types match (zero extra copy).
    const size_t hw = static_cast<size_t>(
        std::max<idx_t>(1, TaskScheduler::GetScheduler(ctx).NumberOfThreads()));
    const size_t workers = std::min<size_t>(
        {GetWideFetchPool().Size() + 1u, hw, n_cols / 8u});
    if (n_cols < 16u || rids.size() >= 32u || workers <= 1u) {
        if (exact_types_match) {
            if (!tz.FetchRowsByIds64(rids, col_ids, out, err) || out.size() != out_n) {
                return false;
            }
            return true;
        }
        DataChunk fetched;
        fetched.Initialize(ctx, out_types);
        if (!tz.FetchRowsByIds64(rids, col_ids, fetched, err) || fetched.size() != out_n) {
            return false;
        }
        for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
            VectorOperations::Copy(fetched.data[col], out.data[col], out_n, 0, 0);
        }
        out.SetCardinality(out_n);
        return true;
    }

    // Wide-row small-K materialization (e.g. SELECT * ... LIMIT 10): partition columns into
    // disjoint slices and fetch/decode concurrently on the persistent worker pool, so columns
    // requiring full-RG inner decode (e.g. delta-encoded fixed columns) run in parallel.
    struct ColSlice {
        size_t begin_col;
        size_t end_col;
        std::vector<uint32_t> slice_cids;
        DataChunk slice_chunk;
        std::string slice_err;
        bool ok;
        ColSlice() : begin_col(0u), end_col(0u), ok(false) {}
    };
    std::vector<ColSlice> slices(workers);
    for (size_t w = 0u; w < workers; ++w) {
        const size_t b = (w * n_cols) / workers;
        const size_t e = ((w + 1u) * n_cols) / workers;
        slices[w].begin_col = b;
        slices[w].end_col = e;
        slices[w].slice_cids.assign(col_ids.begin() + static_cast<std::ptrdiff_t>(b),
                                    col_ids.begin() + static_cast<std::ptrdiff_t>(e));
    }

    std::atomic<bool> any_failed(false);
    GetWideFetchPool().ParallelFor(workers, [&](size_t w) {
        if (any_failed.load(std::memory_order_acquire)) return;
        ColSlice &sl = slices[w];
        if (sl.slice_cids.empty()) {
            sl.ok = true;
            return;
        }
        if (!tz.FetchRowsByIds64(rids, sl.slice_cids, sl.slice_chunk, sl.slice_err) ||
            sl.slice_chunk.size() != out_n) {
            sl.ok = false;
            any_failed.store(true, std::memory_order_release);
            return;
        }
        sl.ok = true;
    });

    for (size_t w = 0u; w < workers; ++w) {
        if (!slices[w].ok) {
            err = slices[w].slice_err.empty() ? "parallel tzdb wide-row fetch failed"
                                              : slices[w].slice_err;
            return false;
        }
    }

    for (size_t w = 0u; w < workers; ++w) {
        ColSlice &sl = slices[w];
        const size_t cnt = sl.end_col - sl.begin_col;
        for (size_t j = 0u; j < cnt; ++j) {
            VectorOperations::Copy(sl.slice_chunk.data[j], out.data[sl.begin_col + j], out_n, 0, 0);
        }
    }
    out.SetCardinality(out_n);
    return true;
}

void FetchLateMaterializedRows(ExecutionContext &context, DataChunk &output,
                               const NativePlan &plan,
                               const vector<int64_t> &ordered_rowids) {
    if (!plan.ordered_late_materialized || !plan.ordered_fetch_scan ||
        plan.ordered_fetch_output_sources.size() != plan.types.size()) {
        throw InternalException("late-materialized ordered fetch metadata is incomplete");
    }
    if (ordered_rowids.size() > STANDARD_VECTOR_SIZE) {
        throw InternalException(
            "late-materialized ordered fetch exceeds one output vector");
    }

    auto &scan = *plan.ordered_fetch_scan;
    if (!scan.bind_data) {
        throw InternalException("late-materialized fetch scan is not bound");
    }
    auto &bind_data = scan.bind_data->Cast<TableScanBindData>();
    if (!bind_data.table.IsDuckTable()) {
        throw InternalException("late-materialized fetch requires DuckDB table storage");
    }
    auto &duck_table = bind_data.table.Cast<DuckTableEntry>();
    auto &storage = duck_table.GetStorage();

    vector<StorageIndex> storage_columns;
    storage_columns.reserve(plan.ordered_fetch_output_sources.size());
    for (idx_t output_index = 0;
         output_index < plan.ordered_fetch_output_sources.size(); output_index++) {
        const auto source_index = plan.ordered_fetch_output_sources[output_index];
        if (source_index >= scan.column_ids.size() ||
            source_index >= scan.output_types.size() ||
            scan.output_types[source_index] != plan.types[output_index]) {
            throw InternalException(
                "late-materialized fetch output does not match its stored column");
        }
        storage_columns.push_back(
            ResolveLateFetchStorageIndex(bind_data.table, scan.column_ids[source_index]));
    }

    if (std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(context.client, duck_table)) {
        if (ordered_rowids.empty()) {
            output.SetCardinality(0);
            return;
        }
        std::vector<uint64_t> rids64(ordered_rowids.size());
        for (idx_t row = 0; row < ordered_rowids.size(); ++row) {
            if (ordered_rowids[row] < 0) {
                throw InternalException("late-materialized fetch received a negative rowid");
            }
            rids64[row] = static_cast<uint64_t>(ordered_rowids[row]);
        }
        std::vector<uint32_t> col_ids(storage_columns.size());
        for (size_t c = 0; c < storage_columns.size(); ++c) {
            col_ids[c] = static_cast<uint32_t>(storage_columns[c].GetPrimaryIndex());
        }
        std::string err;
        if (!TqexFetchTzdbRowsFast(context.client, *tz, rids64, col_ids, plan.types, output, err) ||
            output.size() != ordered_rowids.size()) {
            throw InternalException("late-materialized tzdb rowid fetch failed: %s", err.c_str());
        }
        tqex::SetStorageBackend("tzdb");
        tqex::SetStorageIoTransport(tqex::IoTransportKindToName(tz->transport_kind()));
        return;
    }

    auto &transaction = DuckTransaction::Get(context.client, duck_table.catalog);
    auto &local_storage = LocalStorage::Get(transaction);
    ColumnFetchState persistent_fetch_state;
    ColumnFetchState local_fetch_state;
    Vector rowid_vector(LogicalType::ROW_TYPE, std::max<idx_t>(ordered_rowids.size(), 1));
    auto rowid_data = FlatVector::GetData<row_t>(rowid_vector);
    bool all_persistent = true;
    for (idx_t row = 0; row < ordered_rowids.size(); ++row) {
        if (ordered_rowids[row] < 0) {
            throw InternalException("late-materialized fetch received a negative rowid");
        }
        rowid_data[row] = NumericCast<row_t>(ordered_rowids[row]);
        all_persistent &= rowid_data[row] < MAX_ROW_ID;
    }
    if (all_persistent) {
        // Wide, sparse projections can block on independent storage pages. Fetch
        // disjoint column ranges with private pin state in the same snapshot.
        const idx_t workers = std::min<idx_t>({8, storage_columns.size() / 12,
            idx_t(TaskScheduler::GetScheduler(context.client).NumberOfThreads())});
        if (workers > 1 && !ordered_rowids.empty() && ordered_rowids.size() <= 64) {
            struct Part {
                vector<StorageIndex> columns;
                DataChunk chunk;
                ColumnFetchState pins;
                std::exception_ptr error;
            };
            std::vector<Part> parts(workers);
            for (idx_t w = 0; w < workers; ++w) {
                vector<LogicalType> types;
                for (idx_t c = w * storage_columns.size() / workers;
                     c < (w + 1) * storage_columns.size() / workers; ++c) {
                    parts[w].columns.push_back(std::move(storage_columns[c]));
                    types.push_back(plan.types[c]);
                }
                parts[w].chunk.Initialize(context.client, types);
            }
            auto fetch = [&](idx_t w) {
                try {
                    auto &p = parts[w];
                    storage.Fetch(transaction, p.chunk, p.columns, rowid_vector,
                                  ordered_rowids.size(), p.pins);
                    if (p.chunk.size() != ordered_rowids.size())
                        throw InternalException("late-materialized rowid was not visible in the query transaction");
                } catch (...) {
                    parts[w].error = std::current_exception();
                }
            };
            std::vector<std::thread> threads;
            try {
                for (idx_t w = 1; w < workers; ++w) threads.emplace_back(fetch, w);
                fetch(0);
            } catch (...) {
                for (auto &t : threads) t.join();
                throw;
            }
            for (auto &t : threads) t.join();
            idx_t col = 0;
            for (auto &p : parts) {
                if (p.error) std::rethrow_exception(p.error);
                // Deep-copy into output's owned buffers while p.pins holds storage blocks pinned
                for (auto &v : p.chunk.data) {
                    VectorOperations::Copy(v, output.data[col++], ordered_rowids.size(), 0, 0);
                }
            }
            output.SetCardinality(ordered_rowids.size());
            return;
        }
        DataChunk fetched;
        fetched.Initialize(context.client, plan.types);
        storage.Fetch(transaction, fetched, storage_columns, rowid_vector,
                      ordered_rowids.size(), persistent_fetch_state);
        if (fetched.size() != ordered_rowids.size()) {
            throw InternalException("late-materialized rowid was not visible in the query transaction");
        }
        for (idx_t col = 0; col < fetched.ColumnCount(); ++col) {
            VectorOperations::Copy(fetched.data[col], output.data[col], ordered_rowids.size(), 0, 0);
        }
        output.SetCardinality(ordered_rowids.size());
        return;
    }
    DataChunk fetched_row;
    fetched_row.Initialize(context.client, plan.types);

    output.SetCardinality(ordered_rowids.size());
    for (idx_t output_row = 0; output_row < ordered_rowids.size(); output_row++) {
        const auto rowid = NumericCast<row_t>(ordered_rowids[output_row]);
        if (rowid < 0) {
            throw InternalException("late-materialized fetch received a negative rowid");
        }
        rowid_data[0] = rowid;
        fetched_row.Reset();
        if (rowid >= MAX_ROW_ID) {
            local_storage.FetchChunk(storage, rowid_vector, 1, storage_columns,
                                     fetched_row, local_fetch_state);
        } else {
            storage.Fetch(transaction, fetched_row, storage_columns, rowid_vector, 1,
                          persistent_fetch_state);
        }
        if (fetched_row.size() != 1) {
            throw InternalException(
                "late-materialized rowid was not visible in the query transaction");
        }
        for (idx_t column = 0; column < plan.types.size(); column++) {
            output.SetValue(column, output_row, fetched_row.GetValue(column, 0));
        }
    }
}

idx_t GroupedKeyCount(const NativePlan &plan) {
    return plan.grouped_keys.empty() ? 1 : plan.grouped_keys.size();
}

idx_t GroupedAggregateSourceOffset(const NativePlan &plan) {
    return GroupedKeyCount(plan) + plan.grouped_affine_outputs.size() +
           plan.grouped_literal_outputs.size();
}

Value GroupedLiteralOutputValue(const NativePlan &plan,
                                idx_t literal_index) {
    if (literal_index >= plan.grouped_literal_outputs.size()) {
        throw InternalException(
            "native grouped literal output index is out of range");
    }
    return plan.grouped_literal_outputs[literal_index].value;
}

const LogicalType &GroupedKeyType(const NativePlan &plan, idx_t key_index) {
    if (!plan.grouped_keys.empty()) {
        if (key_index >= plan.grouped_keys.size()) {
            throw InternalException("native grouped key index is out of range");
        }
        return plan.grouped_keys[key_index].logical_type;
    }
    if (key_index != 0) {
        throw InternalException("native grouped key index is out of range");
    }
    return plan.grouped_group_key_type;
}

Value GroupedKeyValue(const LogicalType &type, int64_t group_id) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        return Value::TINYINT(NumericCast<int8_t>(group_id));
    case LogicalTypeId::SMALLINT:
        return Value::SMALLINT(NumericCast<int16_t>(group_id));
    case LogicalTypeId::INTEGER:
        return Value::INTEGER(NumericCast<int32_t>(group_id));
    case LogicalTypeId::BIGINT:
        return Value::BIGINT(group_id);
    case LogicalTypeId::UTINYINT:
        return Value::UTINYINT(NumericCast<uint8_t>(group_id));
    case LogicalTypeId::USMALLINT:
        return Value::USMALLINT(NumericCast<uint16_t>(group_id));
    case LogicalTypeId::UINTEGER:
        return Value::UINTEGER(NumericCast<uint32_t>(group_id));
    case LogicalTypeId::UBIGINT:
        return Value::UBIGINT(NumericCast<uint64_t>(group_id));
    case LogicalTypeId::DATE:
        return Value::DATE(date_t(NumericCast<int32_t>(group_id)));
    case LogicalTypeId::TIMESTAMP:
        return Value::TIMESTAMP(timestamp_t(group_id));
    case LogicalTypeId::TIMESTAMP_TZ:
        return Value::TIMESTAMPTZ(timestamp_tz_t(group_id));
    case LogicalTypeId::BOOLEAN:
        return Value::BOOLEAN(group_id != 0);
    case LogicalTypeId::DECIMAL:
        if (type.InternalType() != PhysicalType::INT64) {
            throw InternalException(
                "native grouped DECIMAL key is not an INT64 carrier");
        }
        return Value::DECIMAL(group_id, DecimalType::GetWidth(type),
                              DecimalType::GetScale(type));
    default:
        throw InternalException("unsupported grouped key output type");
    }
}

void ExecFlushSparseScanChunks(const NativePlan &plan, TqexExecutionSourceStateShared &state,
                               const vector<DataChunk *> &chunks) {
    auto &full_state = static_cast<exec_detail::TqexExecutionSourceState &>(state);
    exec_detail::NativeScanMorsel morsel(plan, full_state);
    for (idx_t i = 0; i < chunks.size(); ++i) {
        if (chunks[i]) {
            morsel.Append(*chunks[i]);
        }
    }
    morsel.Flush(full_state);
}

bool ExecSmallTextWindowEligible(const NativePlan &plan,
                                 const TqexExecutionSourceStateShared &state) {
    const auto &full_state = static_cast<const exec_detail::TqexExecutionSourceState &>(state);
    return exec_detail::NativeGroupedScanMorsel::SmallTextWindowEligible(plan, full_state);
}

bool ExecFinishSmallTextMatches(const NativePlan &plan, TqexExecutionSourceStateShared &state,
                                idx_t key_idx, idx_t text_idx,
                                const vector<vector<std::pair<Value, Value>>> &results,
                                DataChunk &output) {
    auto &full_state = static_cast<exec_detail::TqexExecutionSourceState &>(state);
    exec_detail::NativeGroupedScanMorsel morsel(plan, full_state);
    for (idx_t i = 0; i < results.size(); ++i) {
        for (idx_t j = 0; j < results[i].size(); ++j) {
            morsel.AppendSmallTextMatch(key_idx, text_idx, results[i][j].first,
                                        results[i][j].second);
        }
    }
    return morsel.FinishSmallTextWindow(full_state, output);
}

} // namespace tqex
} // namespace duckdb
